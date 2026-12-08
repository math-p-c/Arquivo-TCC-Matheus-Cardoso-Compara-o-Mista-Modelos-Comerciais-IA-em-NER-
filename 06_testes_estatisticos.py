import os
from itertools import combinations
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

PASTA_SAIDA = "resultados"

def holm_bonferroni(p_valores):
    """Aplica a correção de Holm-Bonferroni a uma lista de p-valores."""
    m = len(p_valores)
    indices_ordenados = np.argsort(p_valores)
    p_ajustados = np.zeros(m)
    
    max_p = 0.0
    for rank, idx in enumerate(indices_ordenados):
        p_corr = p_valores[idx] * (m - rank)
        max_p = max(max_p, p_corr)
        p_ajustados[idx] = min(max_p, 1.0)
    return p_ajustados

def executar_testes_estatisticos():
    print("=" * 85)
    print("📈 SCRIPT 6: VALIDAÇÃO DE BLOCOS E TESTES ESTATÍSTICOS (FRIEDMAN + WILCOXON)")
    print("=" * 85)

    caminho_csv = os.path.join(PASTA_SAIDA, "02_metricas_globais_50_rodadas.csv")
    if not os.path.exists(caminho_csv):
        print(f"❌ Erro: Arquivo '{caminho_csv}' não encontrado!")
        return

    df = pd.read_csv(caminho_csv)

    # 1. Validação rigorosa da estrutura do CSV
    if len(df) != 50:
        print(f"❌ Erro estrutural: Esperadas 50 linhas, encontradas {len(df)}.")
        return

    if df[['Ordem', 'Medicamento', 'Modelo', 'F1_Unico']].isna().any().any():
        print("❌ Erro estrutural: Existem valores ausentes (NaN) nas colunas críticas.")
        return

    duplicatas = df.duplicated(subset=['Ordem', 'Modelo']).sum()
    if duplicatas > 0:
        print(f"❌ Erro estrutural: Existem {duplicatas} combinações duplicadas de Ordem x Modelo.")
        return

    # Verifica se cada Ordem corresponde exatamente ao mesmo Medicamento em todos os modelos
    check_meds = df.groupby('Ordem')['Medicamento'].nunique()
    if (check_meds != 1).any():
        print("❌ Erro estrutural: Uma mesma Ordem está associada a medicamentos diferentes!")
        return

    print("✅ Validação estrutural concluída: 10 blocos experimentais (bulas) x 5 modelos íntegros.\n")

    # 2. Monta matriz de blocos (10 bulas x 5 modelos)
    piv = df.pivot(index='Ordem', columns='Modelo', values='F1_Unico')
    modelos = ['Qwen', 'Gemini', 'Mistral', 'DeepSeek', 'GPT']
    piv = piv[modelos]

    # 3. Teste de Friedman Global
    stat_f, p_f = friedmanchisquare(*[piv[m] for m in modelos])
    print(f"📌 TESTE DE FRIEDMAN GLOBAL (F1-Score Exato):")
    print(f"   - Estatística Qui-quadrado (chi2) = {stat_f:.4f}")
    print(f"   - p-valor global                  = {p_f:.4f} ({'SIGNIFICATIVO (p < 0.05)' if p_f < 0.05 else 'Não significativo'})\n")

    # 4. Teste de Wilcoxon Pareado (Todos os 10 pares possíveis) + Holm-Bonferroni
    pares = list(combinations(modelos, 2))
    resultados_pares = []
    p_brutos = []

    for m1, m2 in pares:
        diff = piv[m1] - piv[m2]
        med_diff = diff.mean()
        # Tratamento explícito caso todas as diferenças sejam zero
        if np.allclose(diff, 0):
            stat_w, p_w = 0.0, 1.0
            obs = "Resultados idênticos"
        else:
            stat_w, p_w = wilcoxon(piv[m1], piv[m2], zero_method='wilcox')
            obs = "Calculado"

        p_brutos.append(p_w)
        resultados_pares.append({
            'Modelo_A': m1,
            'Modelo_B': m2,
            'Diferenca_Media_pp': round(med_diff, 2),
            'Estatistica_W': round(stat_w, 4),
            'p_valor_Original': round(p_w, 4),
            'Observacao': obs
        })

    p_corrigidos = holm_bonferroni(p_brutos)
    for idx, item in enumerate(resultados_pares):
        p_adj = round(float(p_corrigidos[idx]), 4)
        item['p_valor_Holm'] = p_adj
        item['Significativo_005'] = 'Sim' if p_adj < 0.05 else 'Não'

    df_wilcoxon = pd.DataFrame(resultados_pares)
    caminho_wil = os.path.join(PASTA_SAIDA, "06_testes_estatisticos_wilcoxon.csv")
    df_wilcoxon.to_csv(caminho_wil, index=False, encoding='utf-8')

    print("📌 COMPARAÇÕES PAREADAS DE WILCOXON (10 PARES + CORREÇÃO DE HOLM-BONFERRONI):")
    print(df_wilcoxon[['Modelo_A', 'Modelo_B', 'Diferenca_Media_pp', 'p_valor_Original', 'p_valor_Holm', 'Significativo_005']].to_string(index=False))
    print(f"\n💾 Tabela estatística salva em: {caminho_wil}")

if __name__ == '__main__':
    executar_testes_estatisticos()
