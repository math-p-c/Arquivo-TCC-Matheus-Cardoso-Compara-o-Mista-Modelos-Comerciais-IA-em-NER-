import os
import re
import glob
import json
import xml.etree.ElementTree as ET
import pandas as pd

CATEGORIAS = ['COISA', 'VALOR', 'PESSOA', 'ORGANIZACAO', 'TEMPO', 'LOCAL']
IAS_ESPERADAS = ['gpt', 'gemini', 'deepseek', 'mistral', 'qwen']
MAPA_NOMES = {'gpt': 'GPT', 'gemini': 'Gemini', 'deepseek': 'DeepSeek', 'mistral': 'Mistral', 'qwen': 'Qwen'}
PASTA_SAIDA = "resultados"

def normalizar(texto):
    if not texto:
        return ""
    return re.sub(r'\s+', ' ', str(texto).strip().lower())

def ler_xml_unico(caminho):
    root = ET.parse(caminho).getroot()
    entidades = set()
    for em in root.findall('.//EM'):
        cat = em.attrib.get('CATEG', '').strip().upper()
        termo = normalizar("".join(em.itertext()))
        if termo and cat:
            entidades.add((termo, cat))
    return entidades

def ler_json_unico(caminho):
    with open(caminho, 'r', encoding='utf-8') as f:
        dados = json.load(f)
    lista = dados.get('entidades') if isinstance(dados, dict) else dados
    entidades = set()
    for item in lista:
        termo = normalizar(item.get('entidade', ''))
        cat = str(item.get('categoria', '')).strip().upper()
        if termo and cat:
            entidades.add((termo, cat))
    return entidades

def calc_prf(tp, fp, fn):
    p = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
    r = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 2), round(r, 2), round(f1, 2)

def executar_analise_categorias():
    print("=" * 85)
    print("📊 SCRIPT 4: MÉTRICAS POR CATEGORIA E MATRIZES DE CONFUSÃO INDIVIDUAIS")
    print("=" * 85)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    # Acumuladores de TP, FP, FN por modelo e categoria
    cont_cat = {ia: {c: {'TP': 0, 'FP': 0, 'FN': 0} for c in CATEGORIAS} for ia in IAS_ESPERADAS}

    # Matrizes de confusão individuais (Gabarito [linha] x Predito IA [coluna])
    matrizes = {ia: pd.DataFrame(0, index=CATEGORIAS, columns=CATEGORIAS) for ia in IAS_ESPERADAS}
    erros_ambiguos = {ia: 0 for ia in IAS_ESPERADAS}

    for pasta in pastas:
        med = re.sub(r'^Med\s+\d+\s+', '', os.path.basename(pasta), flags=re.I).strip().lower()
        gab = ler_xml_unico(os.path.join(pasta, f"bula_{med}_anotada.xml"))

        # Mapeia todas as categorias associadas a cada termo no gabarito desta bula
        mapa_termo_cats = {}
        for termo, cat in gab:
            mapa_termo_cats.setdefault(termo, set()).add(cat)

        for ia in IAS_ESPERADAS:
            pred = ler_json_unico(os.path.join(pasta, f"{ia}_{med}.json"))

            # 1. Métricas por Categoria (Micro-agregação nas 10 bulas)
            for c in CATEGORIAS:
                g_c = {t for t, cat in gab if cat == c}
                p_c = {t for t, cat in pred if cat == c}
                cont_cat[ia][c]['TP'] += len(p_c.intersection(g_c))
                cont_cat[ia][c]['FP'] += len(p_c - g_c)
                cont_cat[ia][c]['FN'] += len(g_c - p_c)

            # 2. Matriz de Confusão de Categoria (Termo exato, mas categoria incorreta)
            fps = pred - gab
            for termo_ia, cat_ia in fps:
                if termo_ia in mapa_termo_cats and cat_ia in CATEGORIAS:
                    cats_reais = mapa_termo_cats[termo_ia]
                    if len(cats_reais) == 1:
                        cat_real = next(iter(cats_reais))
                        if cat_real in CATEGORIAS:
                            matrizes[ia].loc[cat_real, cat_ia] += 1
                    else:
                        # Termo aparece com múltiplas categorias no gabarito (não escolhe arbitrariamente)
                        erros_ambiguos[ia] += 1

    os.makedirs(PASTA_SAIDA, exist_ok=True)

    # Salva Métricas Detalhadas por Categoria
    linhas_cat = []
    for ia in IAS_ESPERADAS:
        for c in CATEGORIAS:
            d = cont_cat[ia][c]
            p, r, f1 = calc_prf(d['TP'], d['FP'], d['FN'])
            linhas_cat.append({
                'Modelo': MAPA_NOMES[ia], 'Categoria': c,
                'TP': d['TP'], 'FP': d['FP'], 'FN': d['FN'],
                'Precision': p, 'Recall': r, 'F1_Score': f1
            })

    df_cat = pd.DataFrame(linhas_cat)
    df_cat.to_csv(os.path.join(PASTA_SAIDA, "04_metricas_por_categoria.csv"), index=False, encoding='utf-8')

    tabela_f1 = df_cat.pivot(index='Modelo', columns='Categoria', values='F1_Score')
    tabela_f1.to_csv(os.path.join(PASTA_SAIDA, "04_tabela_f1_categorias.csv"), encoding='utf-8')

    # Salva Matrizes Individuais e Soma Global
    matriz_global = pd.DataFrame(0, index=CATEGORIAS, columns=CATEGORIAS)
    for ia in IAS_ESPERADAS:
        matrizes[ia].to_csv(os.path.join(PASTA_SAIDA, f"04_matriz_confusao_{ia}.csv"), encoding='utf-8')
        matriz_global += matrizes[ia]

    matriz_global.to_csv(os.path.join(PASTA_SAIDA, "04_matriz_confusao_global.csv"), encoding='utf-8')

    print("\n📌 F1-SCORE (%) EXATO POR MODELO E CATEGORIA:")
    print(tabela_f1.to_string())

    print("\n📌 MATRIZ DE CONFUSÃO GLOBAL (LINHA = GABARITO REAL | COLUNA = PREDITO PELA IA):")
    print(matriz_global.to_string())

    print("\n📌 ERROS DE CATEGORIA EM TERMOS AMBÍGUOS (MULTI-CATEGORIA NO XML):")
    for ia in IAS_ESPERADAS:
        print(f"  - {MAPA_NOMES[ia]}: {erros_ambiguos[ia]} ocorrência(s)")

    print(f"\n💾 Tabelas e matrizes individuais salvas na pasta '{PASTA_SAIDA}/'!")

if __name__ == '__main__':
    executar_analise_categorias()
