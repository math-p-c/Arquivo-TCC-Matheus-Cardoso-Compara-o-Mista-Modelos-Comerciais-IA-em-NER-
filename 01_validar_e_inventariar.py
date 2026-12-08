import os
import re
import glob
import json
import xml.etree.ElementTree as ET
import pandas as pd

CATEGORIAS_VALIDAS = {'COISA', 'VALOR', 'PESSOA', 'ORGANIZACAO', 'TEMPO', 'LOCAL'}
IAS_ESPERADAS = ['gpt', 'gemini', 'deepseek', 'mistral', 'qwen']
PASTA_SAIDA = "resultados"

def normalizar(texto):
    if not texto:
        return ""
    return re.sub(r'\s+', ' ', str(texto).strip().lower())

def executar_validacao():
    print("=" * 80)
    print("🔍 SCRIPT 1: VALIDAÇÃO DE INTEGRIDADE, CATEGORIAS E INVENTÁRIO")
    print("=" * 80)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    erros = []
    inventario = []

    for pasta in pastas:
        nome_pasta = os.path.basename(pasta)
        ordem = int(re.search(r'Med\s+(\d+)', nome_pasta, re.I).group(1))
        med = re.sub(r'^Med\s+\d+\s+', '', nome_pasta, flags=re.I).strip().lower()

        arq_txt = os.path.join(pasta, f"bula_{med}.txt")
        arq_xml = os.path.join(pasta, f"bula_{med}_anotada.xml")

        # 1. Valida TXT
        tam_kb, palavras = 0.0, 0
        if not os.path.exists(arq_txt):
            erros.append(f"[{nome_pasta}] TXT ausente.")
        else:
            tam_kb = round(os.path.getsize(arq_txt) / 1024, 2)
            with open(arq_txt, 'r', encoding='utf-8') as f:
                txt = f.read().strip()
                if not txt:
                    erros.append(f"[{nome_pasta}] TXT vazio.")
                palavras = len(txt.split())

        # 2. Valida XML e suas categorias
        if not os.path.exists(arq_xml):
            erros.append(f"[{nome_pasta}] XML ausente.")
        else:
            try:
                root = ET.parse(arq_xml).getroot()
                brutas = []
                for em in root.findall('.//EM'):
                    cat = em.attrib.get('CATEG', '').strip().upper()
                    termo = normalizar("".join(em.itertext()))
                    if not termo:
                        erros.append(f"[{nome_pasta}] Tag <EM> sem texto no XML.")
                    elif cat not in CATEGORIAS_VALIDAS:
                        erros.append(f"[{nome_pasta}] Categoria inválida no XML: '{cat}' ({termo})")
                    else:
                        brutas.append((termo, cat))

                unicas = set(brutas)
                cont_cat = {c: sum(1 for _, cat in unicas if cat == c) for c in sorted(CATEGORIAS_VALIDAS)}
                inventario.append({
                    'Ordem': ordem, 'Medicamento': med, 'Tamanho_KB': tam_kb,
                    'Palavras': palavras, 'Ocorrencias_Brutas': len(brutas),
                    'Entidades_Unicas': len(unicas), **cont_cat
                })
            except Exception as e:
                erros.append(f"[{nome_pasta}] Erro no XML: {e}")

        # 3. Valida JSONs e suas categorias
        for ia in IAS_ESPERADAS:
            arq_json = os.path.join(pasta, f"{ia}_{med}.json")
            if not os.path.exists(arq_json):
                erros.append(f"[{nome_pasta}] JSON ausente: {ia}_{med}.json")
                continue
            try:
                with open(arq_json, 'r', encoding='utf-8') as f:
                    dados = json.load(f)
                lista = dados.get('entidades') if isinstance(dados, dict) else dados
                if not isinstance(lista, list) or len(lista) == 0:
                    erros.append(f"[{nome_pasta}] JSON vazio ou mal estruturado: {ia}_{med}.json")
                    continue
                for idx, item in enumerate(lista):
                    ent = normalizar(item.get('entidade', ''))
                    cat = str(item.get('categoria', '')).strip().upper()
                    if not ent:
                        erros.append(f"[{nome_pasta}] Entidade vazia no item {idx} de {ia}_{med}.json")
                    elif cat not in CATEGORIAS_VALIDAS:
                        erros.append(f"[{nome_pasta}] Categoria inválida '{cat}' em {ia}_{med}.json ({ent})")
            except Exception as e:
                erros.append(f"[{nome_pasta}] Falha ao ler {ia}_{med}.json: {e}")

    if not erros:
        print("✅ SUCESSO: Todos os 70 arquivos estão coerentes e 100% das entidades possuem categorias válidas!\n")
    else:
        print(f"⚠️ ATENÇÃO: {len(erros)} inconsistências encontradas:")
        for e in erros:
            print("  -", e)
        print()

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    df_inv = pd.DataFrame(inventario)
    df_inv.to_csv(os.path.join(PASTA_SAIDA, "01_inventario_corpus.csv"), index=False, encoding='utf-8')
    print("📊 INVENTÁRIO DO CORPUS SALVO EM 'resultados/01_inventario_corpus.csv'")

if __name__ == '__main__':
    executar_validacao()
