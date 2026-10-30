# TCC - Interpretabilidade de modelos na predição de doença hepática (ILPD)

Código e texto do meu Trabalho de Curso no IF Goiano - Campus Urutaí, orientado pelo prof. Junio Cesar de Lima.

O trabalho compara a Regressão Logística com três modelos de caixa-preta (Random Forest, XGBoost e LightGBM) na base ILPD (Indian Liver Patient Dataset) e usa valores SHAP para ver em quais exames cada modelo se apoia, inclusive separando por sexo.

## Como rodar

Precisa do R (usei a versão 4.5). Com o diretório de trabalho na raiz do projeto:

```r
source("ExecutarTudo.R")
```

Esse script instala os pacotes que faltarem e roda as etapas em ordem. Também dá pra rodar cada script separado, desde que os arquivos da etapa anterior já existam.

Obs.: o `xgboost` precisa ficar na versão 1.7.8.1 (as versões 2.x não funcionam com o `caret`), e o `fastshap` é instalado pelo arquivo do CRAN.

## Pastas e scripts

- `0.InstalarPacotes.R` a `7.Sensibilidade.R`: as etapas, na ordem (pacotes, carregamento e análise exploratória, pré-processamento, SMOTE, treino dos modelos, avaliação, SHAP e análises de sensibilidade)
- `UtilsPipeline.R`: funções usadas por vários scripts
- `data/`: a base original e os dados intermediários
- `models/`, `results/`, `plots/`, `logs/`: saídas geradas pelo código
- `documentacao/Monografia e Proposta/`: a proposta e a monografia em LaTeX
