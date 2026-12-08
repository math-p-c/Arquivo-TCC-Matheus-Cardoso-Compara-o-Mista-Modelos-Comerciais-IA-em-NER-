# Comparação Mista de Modelos Comerciais de IA para Tarefas de Reconhecimento de Entidades Nomeadas no Contexto Médico

Repositório oficial contendo o conjunto de dados saneados, as extrações em JSON geradas pelos modelos comerciais de linguagem, os scripts modulares de auditoria determinística em Python e os resultados consolidados do Trabalho de Conclusão de Curso (Bacharelado em Sistemas de Informação — IFES, Campus Cachoeiro de Itapemirim).

**Autor:** Matheus Pinheiro Cardoso  
**Orientador:** Prof. Me. Cristiano da Silveira Colombo  

## Sobre

Este estudo realiza uma avaliação mista (quantitativa e comportamental) de cinco interfaces comerciais de Modelos de Linguagem de Grande Porte (**GPT**, **Gemini**, **DeepSeek**, **Mistral** e **Qwen**) na tarefa de Reconhecimento de Entidades Nomeadas (*Named Entity Recognition*, NER) em regime *zero-shot*, aplicada a dez bulas de medicamentos em língua portuguesa anotadas sob seis categorias adaptadas do esquema HAREM (`COISA`, `VALOR`, `PESSOA`, `ORGANIZACAO`, `TEMPO` e `LOCAL`).

Além da extração estruturada (Turno 1), o protocolo avalia a capacidade das próprias interfaces de atuarem como auditoras de suas extrações ao receberem o documento XML padrão-ouro (Turno 2), confrontando suas estimativas com métricas calculadas de forma determinística.

## 📂 Estrutura do Repositório

```text
├── Med 1 ivermectina/                 # Subpastas individuais por medicamento (Med 1 a Med 10)
│   ├── bula_ivermectina_anotada.xml   # Padrão-ouro anotado por especialistas
│   ├── bula_ivermectina.txt           # Texto plano saneado em UTF-8 (entrada do Turno 1)
│   └── <modelo>_ivermectina.json      # Extrações geradas por cada LLM (50 arquivos no total)
├── resultados/                        # Tabelas CSV e gráficos gerados pelos scripts de auditoria
│   └── figuras/                       # Gráficos consolidados em alta resolução (300 DPI)
├── 00_sanear_xml_para_txt.py          # Remove etiquetas XML e gera textos planos em UTF-8
├── 01_validar_e_inventariar.py        # Audita integridade dos 70 arquivos e inventaria o corpus
├── 02_metricas_globais.py             # Calcula métricas globais (com vs. sem desduplicação)
├── 03_correspondencia_parcial.py      # Avalia correspondência parcial e ganhos por categoria
├── 04_metricas_e_matriz_categorias.py # Métricas por classe semântica e matrizes de confusão
├── 05_classificar_erros.py            # Taxonomia mutuamente exclusiva de erros e amostragem
├── 06_testes_estatisticos.py          # Testes de Friedman e Wilcoxon (correção Holm-Bonferroni)
├── 07_gerar_graficos.py               # Gera todas as figuras analíticas do estudo
├── resultado_auto_consolidado.csv     # Registro das autoavaliações declaradas no Turno 2
└── README.md
```

## ⚙️ Como Executar os Scripts

### Pré-requisitos
Certifique-se de ter o **Python 3.10+** instalado e instale as bibliotecas necessárias:

```bash
pip install pandas numpy scipy matplotlib seaborn
```

### Ordem de Execução
Execute os scripts a partir da pasta raiz do repositório:

```bash
python 01_validar_e_inventariar.py
python 02_metricas_globais.py
python 03_correspondencia_parcial.py
python 04_metricas_e_matriz_categorias.py
python 05_classificar_erros.py
python 06_testes_estatisticos.py
python 07_gerar_graficos.py
```

Todas as planilhas `.csv` e os gráficos `.png` serão gerados automaticamente dentro do diretório `resultados/`.

---

## 📊 Resumo dos Principais Resultados

| Modelo | Precisão Exata | Revocação Exata | F1-Score Exato | F1-Score Parcial | Adesão Autoavaliação |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen** (3.7-Plus Auto) | **30,80%** | 33,81% | **31,84%** | 41,32% | 10/10 |
| **Gemini** (4 Auto) | 20,87% | **48,05%** | 28,59% | 40,04% | 10/10 |
| **Mistral** (Vibe / Fast) | 23,30% | 38,29% | 28,30% | **41,52%** | 10/10 |
| **DeepSeek** (Chat) | 21,05% | 40,11% | 26,70% | 39,19% | 10/10 |
| **GPT** (Web / Auto) | 16,98% | 47,12% | 24,59% | 36,87% | 1/10 (recusas) |

---

## 📄 Licença e Uso Acadêmico

Os scripts de auditoria e processamento disponibilizados neste repositório são de livre consulta para fins acadêmicos e de reprodutibilidade científica.
