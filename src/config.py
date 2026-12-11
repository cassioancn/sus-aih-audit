from pathlib import Path
from typing import Dict, List

# Diretórios raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"

# Subdiretórios raw organizados por fonte
RAW_SIH_DIR = RAW_DIR / "sih"
RAW_CNES_DIR = RAW_DIR / "cnes"
RAW_SIGTAP_DIR = RAW_DIR / "sigtap"

# Endpoints oficiais FTP DATASUS
FTP_DATASUS_HOST = "ftp.datasus.gov.br"
FTP_SIH_RD_PATH = "/dissemin/publicos/SIHSUS/200801_/Dados"
FTP_CNES_ST_PATH = "/dissemin/publicos/CNES/200508_/Dados/ST"
FTP_CNES_LT_PATH = "/dissemin/publicos/CNES/200508_/Dados/LT"

FTP_SIGTAP_HOST = "ftp2.datasus.gov.br"
FTP_SIGTAP_PATH = "/pub/sistemas/tup/downloads"

# Configuração padrão do recorte inicial
DEFAULT_UF = "RS"
DEFAULT_N_MONTHS = 3

# Códigos de leitos de UTI no CNES (tabela oficial de especialidades de leito)
# 74-83: UTI Adulto/Pediátrica/Neonatal/Coronariana/Queimados (tipos I, II, III)
# 85-86: UTI Infantil/Neonatal complementar; 51-52: UTI II/III adulto/pediátrico (códigos históricos)
CNES_UTI_LEITO_CODES = {
    "51", "52", "74", "75", "76", "77", "78", "79", "80", "81", "82", "83", "85", "86",
}

# Nomes de grupos SIGTAP (2 primeiros dígitos de PROC_REA)
SIGTAP_GROUPS: Dict[str, str] = {
    "01": "Ações de promoção e prevenção em saúde",
    "02": "Procedimentos com finalidade diagnóstica",
    "03": "Procedimentos clínicos",
    "04": "Procedimentos cirúrgicos",
    "05": "Transplantes de órgãos, tecidos e células",
    "06": "Medicamentos",
    "07": "Órteses, próteses e materiais especiais (OPME)",
    "08": "Ações complementares da atenção à saúde",
}

# Faixas de porte hospitalar (leitos SUS)
def classify_hospital_size(leitos_sus: float) -> str:
    if leitos_sus is None or leitos_sus <= 0:
        return "Sem Leitos / Não Informado"
    if leitos_sus < 50:
        return "Pequeno Porte (<50 leitos)"
    if leitos_sus < 150:
        return "Médio Porte (50-149 leitos)"
    if leitos_sus < 500:
        return "Grande Porte (150-499 leitos)"
    return "Porte Especial (500+ leitos)"

# Limiares de severidade de anomalia (score final calibrado em [0, 1])
SEVERITY_THRESHOLDS = {
    "Crítico": 0.90,
    "Alto": 0.75,
    "Moderado": 0.60,
}

# Colunas essenciais lidas do SIH-SUS (RD)
SIH_KEEP_COLUMNS: List[str] = [
    "UF_ZI", "ANO_CMPT", "MES_CMPT", "ESPEC", "N_AIH", "IDENT", "CEP",
    "MUNIC_RES", "NASC", "SEXO", "UTI_MES_TO", "MARCA_UTI", "UTI_INT_TO",
    "DIAR_ACOM", "QT_DIARIAS", "PROC_SOLIC", "PROC_REA", "VAL_SH", "VAL_SP",
    "VAL_TOT", "VAL_UTI", "US_TOT", "DT_INTER", "DT_SAIDA", "DIAG_PRINC",
    "DIAG_SECUN", "COBRANCA", "NATUREZA", "NAT_JUR", "GESTAO", "MUNIC_MOV",
    "COD_IDADE", "IDADE", "DIAS_PERM", "MORTE", "CAR_INT", "CNES",
    "COMPLEX", "FINANC", "FAEC_TP", "VAL_UCI", "MARCA_UCI",
]


def ensure_dirs() -> None:
    for d in (RAW_SIH_DIR, RAW_CNES_DIR, RAW_SIGTAP_DIR, SILVER_DIR, GOLD_DIR):
        d.mkdir(parents=True, exist_ok=True)
