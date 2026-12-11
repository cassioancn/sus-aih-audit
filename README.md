# 🏥 Auditoria e Detecção de Anomalias em AIHs do SUS (`sus-aih-audit`)

Plataforma analítica e de *Machine Learning* ponta a ponta para **auditoria priorizada e explicável de Autorizações de Internação Hospitalar (AIHs)** do Sistema Único de Saúde (SUS), utilizando 100% de dados abertos oficiais do DATASUS (**SIH-SUS + CNES + SIGTAP**).

---

## 🎯 Problemas de Negócio Resolvidos

Todos os meses o SUS processa ~1 milhão de AIHs. Como é inviável auditar manualmente esse volume, o sistema substitui a auditoria por amostragem aleatória por uma fila priorizada e explicável atacando **5 dores reais**:

1. **Identificação de Upcoding (Superfaturamento por Código):** detecta trocas entre procedimento solicitado (`PROC_SOLIC`) e realizado (`PROC_REA`) com ganho financeiro na tabela oficial SIGTAP e combinações atípicas `CID-10 × Procedimento`.
2. **Desvios de Custo e Permanência Intra-Estrato:** normaliza custos sem UTI (`VAL_TOT - VAL_UTI - VAL_UCI`) e dias de permanência (`DIAS_PERM`) via **Mediana + MAD (Robust Z-Score)** dentro do mesmo `PROC_REA × Porte Hospitalar (CNES) × Uso de UTI` — evitando falsos positivos em cirurgias cardíacas, OPME e UTI longa legítima.
3. **Inconsistências Estruturais (SIH × CNES):** cruza faturamento com cadastro físico de leitos (`CNES-ST` + `CNES-LT`), sinalizando cobrança de UTI sem leito cadastrado, ocupação mensal de UTI > 100% e alta complexidade em hospitais de pequeno porte.
4. **Explicabilidade Acionável (TreeSHAP + Parecer Automático):** cada AIH crítica vem acompanhada de gráfico SHAP interativo e parecer automático em português explicando exatamente os fatores que elevaram o score.
5. **Benchmarking de Eficiência Hospitalar (*Case-Mix Adjusted*):** compara hospitais do mesmo porte ajustando pelo mix exato de procedimentos atendidos (**Índice de Custo Ajustado** e **Índice de Permanência Ajustada**).

---

## 🏗️ Arquitetura (Medallion + ML Híbrido + Streamlit)

- **Ingestão (`src/ingestion/`):**
  - **SIH-SUS (`RD`)** e **CNES (`ST` + `LT`)** via `PySUS 2.x` (espelho oficial HTTPS Parquet) + enriquecimento de nomes de hospitais (API Dados Abertos MS) e municípios (API IBGE).
  - **SIGTAP (Tabela Unificada):** download oficial do ZIP do Ministério da Saúde com parser dinâmico baseado nos arquivos `*_layout.txt` (`tb_procedimento`, `tb_cid`, `rl_procedimento_cid`).
- **Camada Silver & Features (`src/transform/`):** joins analíticos em **DuckDB**, normalização robusta hierárquica (Mediana/MAD) e geração de sinais de upcoding, permanência e capacidade CNES.
- **Modelagem Híbrida & Validação (`src/modeling/`):**
  - Motor determinístico regulatório (SIGTAP + CNES) + Ensemble Não-Supervisionado (`Isolation Forest` + escore estatístico multivariado direcional).
  - Explicabilidade via **TreeSHAP** sobre surrogate `LightGBM` + gerador de parecer em linguagem natural.
  - Validação científica **sem rótulos de fraude**: injeção sintética controlada (5 cenários), teste anti-falso-positivo vs. *Isolation Forest* ingênuo e estabilidade temporal (Spearman).
- **Camada Gold (`data/gold/`):** arquivos Parquet compactados com `zstd` (`1,04 MB` total), prontos para carregamento instantâneo no **Streamlit Community Cloud**.
- **Interface Editorial (`app/`):** roteador `st.navigation` em `app/Home.py` com logo oficial do SUS em SVG, sistema de design editorial (`app/components/ui.py`) e 5 vistas em `app/views/` (`executivo.py`, `fila.py`, `upcoding.py`, `benchmark.py`, `validacao.py`).

---

## 🚀 Como Executar

### 1. Instalar dependências
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Rodar o pipeline completo (Ingestão DATASUS → Silver → ML/SHAP → Gold)
```bash
# Padrão: Rio Grande do Sul (RS), últimos 3 meses consolidados
python -m src.cli --uf RS --months 3

# Exemplo customizado (outra UF ou competências explícitas)
python -m src.cli --uf SC --competencias 202607,202608,202609
```

### 3. Abrir o Dashboard Interativo (Streamlit Multi-Página)
```bash
streamlit run app/Home.py
```

### 4. Rodar a suíte de testes automatizados
```bash
pytest -v
```

---

## 💼 Transferibilidade para o Setor Privado
A mesma arquitetura (normalização robusta intra-estrato + regras de negócio + ensemble não-supervisionado + explicabilidade SHAP) é diretamente aplicável a **auditoria de sinistros de operadoras de saúde (TISS/TUSS)**, **auditoria de notas fiscais de fornecedores** e **detecção de anomalias operacionais/financeiras no varejo**.
