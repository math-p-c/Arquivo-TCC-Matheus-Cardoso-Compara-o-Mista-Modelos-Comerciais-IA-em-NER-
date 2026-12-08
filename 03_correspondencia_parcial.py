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

def avaliar_parcial_detalhado(set_ia, set_gab):
    gab_livre = list(set_gab)
    restante_ia = []
    tp_exato = 0
    exatos_por_cat = {c: 0 for c in CATEGORIAS}

    # 1. Remove os exact matches das duas listas virtuais
    for item in set_ia:
        if item in gab_livre:
            tp_exato += 1
            if item[1] in exatos_por_cat:
                exatos_por_cat[item[1]] += 1
            gab_livre.remove(item)
        else:
            restante_ia.append(item)

    # 2. Busca correspondências parciais apenas nas sobras
    so_parciais = 0
    parciais_por_cat = {c: 0 for c in CATEGORIAS}
    fp_final = 0

    for termo_ia, cat_ia in restante_ia:
        tokens_ia = set(termo_ia.split())
        idx_match = -1
        for idx, (termo_gab, cat_gab) in enumerate(gab_livre):
            if cat_ia == cat_gab:
                tokens_gab = set(termo_gab.split())
                if tokens_ia.intersection(tokens_gab):
                    idx_match = idx
                    break
        if idx_match != -1:
            so_parciais += 1
            if cat_ia in parciais_por_cat:
                parciais_por_cat[cat_ia] += 1
            gab_livre.pop(idx_match)
        else:
            fp_final += 1

    fn_final = len(gab_livre)
    tp_total = tp_exato + so_parciais
    return tp_exato, so_parciais, tp_total, fp_final, fn_final, exatos_por_cat, parciais_por_cat

def executar_correspondencia_parcial():
    print("=" * 85)
    print("⚙️  SCRIPT 3: CORRESPONDÊNCIA PARCIAL (ISOLANDO GANHO SOBRE EXATOS + CATEGORIAS)")
    print("=" * 85)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    linhas = []
    acum_cat = {ia: {c: {'Exatos': 0, 'So_Parciais': 0} for c in CATEGORIAS} for ia in IAS_ESPERADAS}

    for pasta in pastas:
        ordem = int(re.search(r'Med\s+(\d+)', os.path.basename(pasta), re.I).group(1))
        med = re.sub(r'^Med\s+\d+\s+', '', os.path.basename(pasta), flags=re.I).strip().lower()
        gab = ler_xml_unico(os.path.join(pasta, f"bula_{med}_anotada.xml"))

        for ia in IAS_ESPERADAS:
            pred = ler_json_unico(os.path.join(pasta, f"{ia}_{med}.json"))
            tp_ex, so_pa, tp_tot, fp, fn, ex_cat, pa_cat = avaliar_parcial_detalhado(pred, gab)
            p, r, f1 = calc_prf(tp_tot, fp, fn)

            for c in CATEGORIAS:
                acum_cat[ia][c]['Exatos'] += ex_cat[c]
                acum_cat[ia][c]['So_Parciais'] += pa_cat[c]

            linhas.append({
                'Ordem': ordem, 'Medicamento': med, 'IA': ia, 'Modelo': MAPA_NOMES[ia],
                'TP_Exato': tp_ex, 'Acertos_So_Parciais': so_pa, 'TP_Parcial_Total': tp_tot,
                'FP_Parcial': fp, 'FN_Parcial': fn,
                'Prec_Parcial': p, 'Rec_Parcial': r, 'F1_Parcial': f1
            })

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(PASTA_SAIDA, "03_correspondencia_parcial_50_rodadas.csv"), index=False, encoding='utf-8')

    resumo = df.groupby('Modelo').agg(
        TP_Exato_Med=('TP_Exato', 'mean'),
        Ganho_Parcial_Med=('Acertos_So_Parciais', 'mean'),
        TP_Total_Med=('TP_Parcial_Total', 'mean'),
        Prec_Parcial=('Prec_Parcial', 'mean'),
        Rec_Parcial=('Rec_Parcial', 'mean'),
        F1_Parcial=('F1_Parcial', 'mean'),
        F1_Parcial_DP=('F1_Parcial', 'std')
    ).round(2).sort_values(by='F1_Parcial', ascending=False)
    resumo.to_csv(os.path.join(PASTA_SAIDA, "03_resumo_correspondencia_parcial.csv"), encoding='utf-8')

    # Salva acertos exatos vs. parciais por categoria
    linhas_cat = []
    for ia in IAS_ESPERADAS:
        for c in CATEGORIAS:
            ex = acum_cat[ia][c]['Exatos']
            pa = acum_cat[ia][c]['So_Parciais']
            linhas_cat.append({'Modelo': MAPA_NOMES[ia], 'Categoria': c, 'Exatos': ex, 'So_Parciais': pa, 'Total_Parcial': ex + pa})
    df_cat = pd.DataFrame(linhas_cat)
    df_cat.to_csv(os.path.join(PASTA_SAIDA, "03_parcial_por_categoria.csv"), index=False, encoding='utf-8')

    print("\n📊 RESUMO CONSOLIDADO — CORRESPONDÊNCIA PARCIAL:")
    print(resumo.to_string())
    print("\n📌 ACERTOS RESGATADOS SÓ POR PARCIAIS (SOMA DAS 10 BULAS POR CATEGORIA):")
    print(df_cat.pivot(index='Modelo', columns='Categoria', values='So_Parciais').to_string())
    print(f"\n💾 Arquivos salvos na pasta '{PASTA_SAIDA}/'!")

if __name__ == '__main__':
    executar_correspondencia_parcial()
