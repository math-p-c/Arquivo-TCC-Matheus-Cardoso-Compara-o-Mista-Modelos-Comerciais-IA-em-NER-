import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PASTA_RES = "resultados"
PASTA_FIG = os.path.join(PASTA_RES, "figuras")

PALETA_IAS = {
    'GPT': '#10a37f',
    'Gemini': '#4285f4',
    'DeepSeek': '#ef4444',
    'Mistral': '#f59e0b',
    'Qwen': '#ec4899'
}

ORDEM_MODELOS = ['Qwen', 'Gemini', 'Mistral', 'DeepSeek', 'GPT']

def gerar_todos_graficos():
    print("=" * 85)
    print("🎨 SCRIPT 7: GERAÇÃO DOS GRÁFICOS FINAIS ATUALIZADOS")
    print("=" * 85)

    os.makedirs(PASTA_FIG, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold'})

    # Carrega CSVs gerados pelos scripts anteriores
    df_inv = pd.read_csv(os.path.join(PASTA_RES, "01_inventario_corpus.csv"))
    df_glob = pd.read_csv(os.path.join(PASTA_RES, "02_metricas_globais_50_rodadas.csv"))
    df_res_glob = pd.read_csv(os.path.join(PASTA_RES, "02_resumo_globais_com_vs_sem_desdup.csv"))
    df_res_parc = pd.read_csv(os.path.join(PASTA_RES, "03_resumo_correspondencia_parcial.csv"))
    df_cat = pd.read_csv(os.path.join(PASTA_RES, "04_metricas_por_categoria.csv"))

    # Prepara rótulos ordenados das bulas
    df_glob['Total_Extraido'] = df_glob['TP_Unico'] + df_glob['FP_Unico']
    df_glob['Desvio_Erro'] = df_glob['FP_Unico'] - df_glob['FN_Unico']
    df_glob['Bula_Label'] = df_glob['Ordem'].astype(str) + ". " + df_glob['Medicamento'].str.replace('_', ' ').str.title()
    df_inv['Bula_Label'] = df_inv['Ordem'].astype(str) + ". " + df_inv['Medicamento'].str.replace('_', ' ').str.title()

    # =========================================================================
    # GRÁFICO 1: Volume Extraído vs. Gabarito Real
    # =========================================================================
    plt.figure(figsize=(12, 6))
    plt.plot(
        df_inv['Bula_Label'], df_inv['Entidades_Unicas'],
        color='black', linestyle='--', marker='s', linewidth=2.2, markersize=7,
        label='Gabarito Real (Especialista)'
    )
    sns.lineplot(
        data=df_glob, x='Bula_Label', y='Total_Extraido', hue='Modelo',
        hue_order=ORDEM_MODELOS, palette=PALETA_IAS, marker='o', linewidth=2, markersize=6
    )
    plt.title('Volume de Entidades Únicas Extraídas por Bula vs. Gabarito Real')
    plt.xlabel('Bula Analisada')
    plt.ylabel('Quantidade de Entidades Únicas')
    plt.xticks(rotation=25, ha='right')
    plt.legend(title='Modelo / Referência', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIG, 'grafico_1_volume_vs_gabarito.png'), dpi=300)
    plt.close()

    # =========================================================================
    # GRÁFICO 2: F1-Score Médio (Correspondência Exata vs. Parcial)
    # =========================================================================
    m_ex = df_res_glob[['Modelo', 'F1_Unico']].rename(columns={'F1_Unico': 'Correspondência Exata'})
    m_pa = df_res_parc[['Modelo', 'F1_Parcial']].rename(columns={'F1_Parcial': 'Correspondência Parcial'})
    df_g2 = pd.merge(m_ex, m_pa, on='Modelo')
    df_g2_melt = df_g2.melt(id_vars='Modelo', var_name='Critério', value_name='F1_Score')

    plt.figure(figsize=(10, 6))
    ax2 = sns.barplot(
        data=df_g2_melt, x='Modelo', y='F1_Score', hue='Critério',
        order=ORDEM_MODELOS, palette=['#1e293b', '#3b82f6']
    )
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9.5)

    plt.title('Desempenho Médio (F1-Score): Correspondência Exata vs. Correspondência Parcial')
    plt.xlabel('Modelo Comercial de LLM')
    plt.ylabel('F1-Score Médio (%)')
    plt.ylim(0, max(df_g2_melt['F1_Score']) + 8)
    plt.legend(title='Critério de Avaliação')
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIG, 'grafico_2_exato_vs_parcial.png'), dpi=300)
    plt.close()

    # =========================================================================
    # GRÁFICO 3: Saldo Líquido de Desvio de Erro (FP - FN)
    # =========================================================================
    plt.figure(figsize=(12, 6))
    plt.axhline(0, color='black', linestyle='--', linewidth=1.6, label='Equilíbrio (FP = FN)')
    sns.lineplot(
        data=df_glob, x='Bula_Label', y='Desvio_Erro', hue='Modelo',
        hue_order=ORDEM_MODELOS, palette=PALETA_IAS, marker='o', linewidth=2, markersize=6
    )
    plt.title('Saldo Líquido de Desvio de Erro por Bula (FP − FN)')
    plt.xlabel('Bula Analisada')
    plt.ylabel('Saldo (Positivo = Excesso | Negativo = Omissão)')
    plt.xticks(rotation=25, ha='right')
    plt.legend(title='Modelo / Referência', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIG, 'grafico_3_desvio_erro.png'), dpi=300)
    plt.close()

    # =========================================================================
    # GRÁFICOS 4 E 5: Autoavaliação vs. Auditoria Real (Separando GPT 1/10)
    # =========================================================================
    if os.path.exists("resultado_auto_consolidado.csv"):
        df_auto = pd.read_csv("resultado_auto_consolidado.csv")
        df_auto['Medicamento'] = df_auto['Medicamento'].str.strip().str.lower()
        df_auto['IA'] = df_auto['IA'].str.strip().str.lower()

        df_comp = pd.merge(df_glob, df_auto, on=['Medicamento', 'IA'], suffixes=('_Real', '_Auto'))
        df_comp['Erro_F1'] = df_comp['F1-Score (%)'] - df_comp['F1_Unico']

        # Gráfico 4: Separa os 4 modelos completos (10/10) do GPT (1/10)
        modelos_completos = ['Qwen', 'Gemini', 'Mistral', 'DeepSeek']
        res_auto = df_comp[df_comp['Modelo'].isin(modelos_completos)].groupby('Modelo').agg(
            Real=('F1_Unico', 'mean'),
            Auto=('F1-Score (%)', 'mean')
        ).reindex(modelos_completos).reset_index()

        # Adiciona GPT separado indicando amostra única (1/10)
        gpt_row = df_comp[df_comp['Modelo'] == 'GPT'].dropna(subset=['F1-Score (%)'])
        if not gpt_row.empty:
            res_auto = pd.concat([res_auto, pd.DataFrame([{
                'Modelo': 'GPT*\n(1/10 rodadas)',
                'Real': gpt_row['F1_Unico'].values[0],
                'Auto': gpt_row['F1-Score (%)'].values[0]
            }])], ignore_index=True)

        df_g4_melt = res_auto.melt(id_vars='Modelo', var_name='Origem', value_name='F1_Score')
        df_g4_melt['Origem'] = df_g4_melt['Origem'].map({
            'Real': 'Auditoria Real (Python)',
            'Auto': 'Autoavaliação Declarada pela IA'
        })

        plt.figure(figsize=(10, 6))
        ax4 = sns.barplot(
            data=df_g4_melt, x='Modelo', y='F1_Score', hue='Origem',
            palette=['#1e293b', '#f59e0b']
        )
        for container in ax4.containers:
            ax4.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9.5)

        plt.axvline(3.5, color='gray', linestyle=':', linewidth=1.5)
        plt.title('F1-Score Médio: Auditoria Real vs. Autoavaliação das LLMs\n(*GPT isolado à direita por responder apenas à 1ª bula e recusar 9/10)')
        plt.xlabel('Modelo Comercial de LLM')
        plt.ylabel('F1-Score (%)')
        plt.ylim(0, max(df_g4_melt['F1_Score']) + 9)
        plt.legend(title='Fonte da Métrica')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_FIG, 'grafico_4_auto_vs_real_f1.png'), dpi=300)
        plt.close()

        # Gráfico 5: Viés longitudinal por bula
        plt.figure(figsize=(12, 6))
        plt.axhline(0, color='black', linestyle='--', linewidth=1.6, label='Calibração Exata (Erro = 0)')
        sns.lineplot(
            data=df_comp, x='Bula_Label', y='Erro_F1', hue='Modelo',
            hue_order=ORDEM_MODELOS, palette=PALETA_IAS, marker='o', linewidth=2, markersize=6
        )
        plt.title('Distorção na Autoavaliação por Bula (F1 Estimado pela IA − F1 Real)')
        plt.xlabel('Bula Analisada')
        plt.ylabel('Diferença em Pontos Percentuais (Acima de 0 = Superestimação)')
        plt.xticks(rotation=25, ha='right')
        plt.legend(title='Modelo / Referência', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_FIG, 'grafico_5_vies_autoavaliacao.png'), dpi=300)
        plt.close()
    else:
        print("⚠️ Aviso: 'resultado_auto_consolidado.csv' não encontrado na raiz. Gráficos 4 e 5 pulados.")

    # =========================================================================
    # GRÁFICO 6: F1-Score Exato por Categoria Semântica e Modelo
    # =========================================================================
    ordem_cats = ['COISA', 'VALOR', 'PESSOA', 'ORGANIZACAO', 'TEMPO', 'LOCAL']
    plt.figure(figsize=(12, 6))
    ax6 = sns.barplot(
        data=df_cat, x='Categoria', y='F1_Score', hue='Modelo',
        order=ordem_cats, hue_order=ORDEM_MODELOS, palette=PALETA_IAS
    )
    plt.title('Desempenho Exato (F1-Score %) por Categoria Semântica e Modelo')
    plt.xlabel('Categoria HAREM Adaptada')
    plt.ylabel('F1-Score Exato (%)')
    plt.ylim(0, max(df_cat['F1_Score']) + 8)
    plt.legend(title='Modelo Comercial', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIG, 'grafico_6_f1_por_categoria.png'), dpi=300)
    plt.close()

    print(f"\n✅ Todos os gráficos finais foram gerados com sucesso em '{PASTA_FIG}/'!")

if __name__ == '__main__':
    gerar_todos_graficos()
