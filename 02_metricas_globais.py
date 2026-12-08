import os
import re
import glob
import json
import xml.etree.ElementTree as ET
import pandas as pd

IAS_ESPERADAS = ['gpt', 'gemini', 'deepseek', 'mistral', 'qwen']
MAPA_NOMES = {'gpt': 'GPT', 'gemini': 'Gemini', 'deepseek': 'DeepSeek', 'mistral': 'Mistral', 'qwen': 'Qwen'}
PASTA_SAIDA = "resultados"

def normalizar(texto):
    if not texto:
        return ""
    return re.sub(r'\s+', ' ', str(texto).strip().lower())

def ler_xml(caminho):
    root = ET.parse(caminho).getroot()
    brutas = []
    for em in root.findall('.//EM'):
        cat = em.attrib.get('CATEG', '').strip().upper()
        termo = normalizar("".join(em.itertext()))
        if termo and cat:
            brutas.append((termo, cat))
    return brutas, set(brutas)

def ler_json(caminho):
    with open(caminho, 'r', encoding='utf-8') as f:
        dados = json.load(f)
    lista = dados.get('entidades') if isinstance(dados, dict) else dados
    brutas = []
    for item in lista:
        termo = normalizar(item.get('entidade', ''))
        cat = str(item.get('categoria', '')).strip().upper()
        if termo and cat:
            brutas.append((termo, cat))
    return brutas, set(brutas)

def calc_prf(tp, fp, fn):
    p = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
    r = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 2), round(r, 2), round(f1, 2)

def executar_metricas_globais():
    print("=" * 80)
    print("⚙️  SCRIPT 2: MÉTRICAS GLOBAIS (COM vs. SEM DESDUPLICAÇÃO)")
    print("=" * 80)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    linhas = []

    for pasta in pastas:
        ordem = int(re.search(r'Med\s+(\d+)', os.path.basename(pasta), re.I).group(1))
        med = re.sub(r'^Med\s+\d+\s+', '', os.path.basename(pasta), flags=re.I).strip().lower()
        gab_bruto, gab_unico = ler_xml(os.path.join(pasta, f"bula_{med}_anotada.xml"))

        for ia in IAS_ESPERADAS:
            ia_bruto, ia_unico = ler_json(os.path.join(pasta, f"{ia}_{med}.json"))

            # 1. Com Desduplicação
            tp_u = len(ia_unico.intersection(gab_unico))
            fp_u = len(ia_unico - gab_unico)
            fn_u = len(gab_unico - ia_unico)
            p_u, r_u, f1_u = calc_prf(tp_u, fp_u, fn_u)

            # 2. Sem Desduplicação (por ocorrência)
            gab_rest = list(gab_bruto)
            tp_b = 0
            for item in ia_bruto:
                if item in gab_rest:
                    tp_b += 1
                    gab_rest.remove(item)
            fp_b = len(ia_bruto) - tp_b
            fn_b = len(gab_rest)
            p_b, r_b, f1_b = calc_prf(tp_b, fp_b, fn_b)

            linhas.append({
                'Ordem': ordem, 'Medicamento': med, 'IA': ia, 'Modelo': MAPA_NOMES[ia],
                # Com Desduplicação
                'TP_Unico': tp_u, 'FP_Unico': fp_u, 'FN_Unico': fn_u,
                'Prec_Unico': p_u, 'Rec_Unico': r_u, 'F1_Unico': f1_u,
                # Sem Desduplicação
                'TP_Bruto': tp_b, 'FP_Bruto': fp_b, 'FN_Bruto': fn_b,
                'Prec_Bruto': p_b, 'Rec_Bruto': r_b, 'F1_Bruto': f1_b
            })

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(PASTA_SAIDA, "02_metricas_globais_50_rodadas.csv"), index=False, encoding='utf-8')

    resumo = df.groupby('Modelo').agg(
        TP_Unico_Med=('TP_Unico', 'mean'), FP_Unico_Med=('FP_Unico', 'mean'), FN_Unico_Med=('FN_Unico', 'mean'),
        Prec_Unico=('Prec_Unico', 'mean'), Rec_Unico=('Rec_Unico', 'mean'),
        F1_Unico=('F1_Unico', 'mean'), F1_Unico_DP=('F1_Unico', 'std'),
        TP_Bruto_Med=('TP_Bruto', 'mean'), FP_Bruto_Med=('FP_Bruto', 'mean'), FN_Bruto_Med=('FN_Bruto', 'mean'),
        Prec_Bruto=('Prec_Bruto', 'mean'), Rec_Bruto=('Rec_Bruto', 'mean'),
        F1_Bruto=('F1_Bruto', 'mean'), F1_Bruto_DP=('F1_Bruto', 'std')
    ).round(2).sort_values(by='F1_Unico', ascending=False)

    resumo.to_csv(os.path.join(PASTA_SAIDA, "02_resumo_globais_com_vs_sem_desdup.csv"), encoding='utf-8')

    print("\n📊 RESUMO CONSOLIDADO (MÉDIAS):")
    print(resumo[['Prec_Unico', 'Rec_Unico', 'F1_Unico', 'F1_Unico_DP', 'Prec_Bruto', 'Rec_Bruto', 'F1_Bruto']].to_string())
    print("\n💾 Arquivos salvos na pasta 'resultados/'!")

if __name__ == '__main__':
    executar_metricas_globais()
