import os
import re
import glob
import json
import random
import unicodedata
import xml.etree.ElementTree as ET
import pandas as pd

IAS_ESPERADAS = ['gpt', 'gemini', 'deepseek', 'mistral', 'qwen']
MAPA_NOMES = {'gpt': 'GPT', 'gemini': 'Gemini', 'deepseek': 'DeepSeek', 'mistral': 'Mistral', 'qwen': 'Qwen'}
STOPWORDS = {'de', 'da', 'do', 'das', 'dos', 'a', 'o', 'as', 'os', 'e', 'em', 'no', 'na', 'nos', 'nas', 'para', 'por', 'com', 'um', 'uma', 'ao', 'aos'}
PASTA_SAIDA = "resultados"

def normalizar(texto):
    if not texto:
        return ""
    return re.sub(r'\s+', ' ', str(texto).strip().lower())

def normalizar_busca_texto(texto):
    # Remove acentos, pontuação e hifens para checagem robusta de existência no TXT
    texto = normalizar(texto)
    texto = unicodedata.normalize('NFKD', texto).encode('ASCII', 'ignore').decode('utf-8')
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def tokens_relevantes(texto):
    toks = set(re.findall(r'\w+', normalizar(texto)))
    rel = toks - STOPWORDS
    return rel if rel else toks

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

def executar_classificacao_erros():
    print("=" * 85)
    print("🔍 SCRIPT 5: CLASSIFICAÇÃO MUTUAMENTE EXCLUSIVA DE ERROS E AMOSTRAGEM")
    print("=" * 85)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    contadores = {
        ia: {
            'Categoria_Errada': 0,
            'Fronteira_Sintatica': 0,
            'Possivel_Alucinacao': 0,
            'Ruido_Fora_Escopo': 0,
            'Omissao_Pura': 0
        } for ia in IAS_ESPERADAS
    }

    pool_exemplos = []

    for pasta in pastas:
        med = re.sub(r'^Med\s+\d+\s+', '', os.path.basename(pasta), flags=re.I).strip().lower()
        gab = ler_xml_unico(os.path.join(pasta, f"bula_{med}_anotada.xml"))

        with open(os.path.join(pasta, f"bula_{med}.txt"), 'r', encoding='utf-8') as f:
            txt_robusto = normalizar_busca_texto(f.read())
            txt_compacto = txt_robusto.replace(" ", "")

        # Mapa de termos no gabarito para checar erro de categoria
        mapa_gab_termo = {}
        for t, c in gab:
            mapa_gab_termo.setdefault(t, set()).add(c)

        for ia in IAS_ESPERADAS:
            pred = ler_json_unico(os.path.join(pasta, f"{ia}_{med}.json"))
            fps = pred - gab
            fns = gab - pred

            # Termos cujas entidades foram extraídas com categoria errada não devem contar como omissão pura
            termos_erro_categoria = set()

            for termo_ia, cat_ia in fps:
                # 1. Erro de Categoria (termo exato existe no gabarito, mas com etiqueta diferente)
                if termo_ia in mapa_gab_termo:
                    contadores[ia]['Categoria_Errada'] += 1
                    termos_erro_categoria.add(termo_ia)
                    cats_reais = "/".join(sorted(mapa_gab_termo[termo_ia]))
                    pool_exemplos.append({
                        'Tipo_Erro': 'Categoria Errada',
                        'Modelo': MAPA_NOMES[ia],
                        'Bula': med,
                        'Extraido_IA': f"{termo_ia} [{cat_ia}]",
                        'Gabarito_Real': f"{termo_ia} [{cats_reais}]"
                    })
                    continue

                # 2. Possível Alucinação (ausente no texto mesmo após normalização robusta e remoção de espaços)
                busca_ia = normalizar_busca_texto(termo_ia)
                if busca_ia and (busca_ia not in txt_robusto) and (busca_ia.replace(" ", "") not in txt_compacto):
                    contadores[ia]['Possivel_Alucinacao'] += 1
                    pool_exemplos.append({
                        'Tipo_Erro': 'Possível Alucinação',
                        'Modelo': MAPA_NOMES[ia],
                        'Bula': med,
                        'Extraido_IA': f"{termo_ia} [{cat_ia}]",
                        'Gabarito_Real': '(Ausente no texto da bula)'
                    })
                    continue

                # 3. Fronteira Sintática (sobreposição de tokens relevantes com contenção parcial)
                tok_ia = tokens_relevantes(termo_ia)
                match_front = None
                for t_gab, c_gab in gab:
                    tok_gab = tokens_relevantes(t_gab)
                    if tok_ia.intersection(tok_gab) and (termo_ia in t_gab or t_gab in termo_ia):
                        match_front = (t_gab, c_gab)
                        break

                if match_front:
                    contadores[ia]['Fronteira_Sintatica'] += 1
                    pool_exemplos.append({
                        'Tipo_Erro': 'Fronteira Sintática',
                        'Modelo': MAPA_NOMES[ia],
                        'Bula': med,
                        'Extraido_IA': f"{termo_ia} [{cat_ia}]",
                        'Gabarito_Real': f"{match_front[0]} [{match_front[1]}]"
                    })
                else:
                    # 4. Ruído / Fora de Escopo (existe no texto, mas não faz parte do gabarito)
                    contadores[ia]['Ruido_Fora_Escopo'] += 1
                    pool_exemplos.append({
                        'Tipo_Erro': 'Ruído / Fora de Escopo',
                        'Modelo': MAPA_NOMES[ia],
                        'Bula': med,
                        'Extraido_IA': f"{termo_ia} [{cat_ia}]",
                        'Gabarito_Real': '(Não anotado no gabarito)'
                    })

            # 5. Omissão Pura (exclui termos que já foram contabilizados como Categoria Errada)
            for t_gab, c_gab in fns:
                if t_gab not in termos_erro_categoria:
                    contadores[ia]['Omissao_Pura'] += 1
                    pool_exemplos.append({
                        'Tipo_Erro': 'Omissão Pura',
                        'Modelo': MAPA_NOMES[ia],
                        'Bula': med,
                        'Extraido_IA': '(Não extraído)',
                        'Gabarito_Real': f"{t_gab} [{c_gab}]"
                    })

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    df_cont = pd.DataFrame.from_dict(contadores, orient='index')
    df_cont.index = [MAPA_NOMES[i] for i in df_cont.index]
    df_cont['Total_Erros_Qualitativos'] = df_cont.sum(axis=1)
    df_cont.to_csv(os.path.join(PASTA_SAIDA, "05_contagem_tipos_erro.csv"), encoding='utf-8')

    # Amostragem aleatória reproduzível (seed=42) priorizando diversidade de modelos e bulas
    random.seed(42)
    df_pool = pd.DataFrame(pool_exemplos)
    amostra_final = []

    for tipo in ['Categoria Errada', 'Fronteira Sintática', 'Possível Alucinação', 'Ruído / Fora de Escopo', 'Omissão Pura']:
        sub = df_pool[df_pool['Tipo_Erro'] == tipo].drop_duplicates(subset=['Extraido_IA', 'Gabarito_Real'])
        # Embaralha com seed fixa e tenta pegar de modelos diferentes
        sub_shuffled = sub.sample(frac=1, random_state=42)
        escolhidos = sub_shuffled.drop_duplicates(subset=['Modelo']).head(3)
        if len(escolhidos) < 3:
            faltam = 3 - len(escolhidos)
            extras = sub_shuffled[~sub_shuffled.index.isin(escolhidos.index)].head(faltam)
            escolhidos = pd.concat([escolhidos, extras])
        amostra_final.append(escolhidos)

    df_amostra = pd.concat(amostra_final, ignore_index=True)
    df_amostra.to_csv(os.path.join(PASTA_SAIDA, "05_amostra_15_exemplos_erros.csv"), index=False, encoding='utf-8')

    print("\n📌 CONTAGEM MUTUAMENTE EXCLUSIVA DE TIPOS DE ERRO POR MODELO:")
    print(df_cont.to_string())
    print("\n📌 AMOSTRA EQUILIBRADA DE 15 EXEMPLOS REAIS (SEED=42):")
    print(df_amostra.to_string(index=False))
    print(f"\n💾 Tabelas salvas na pasta '{PASTA_SAIDA}/'!")

if __name__ == '__main__':
    executar_classificacao_erros()
