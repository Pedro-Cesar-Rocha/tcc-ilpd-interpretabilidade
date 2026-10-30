# =============================================================================
# 7.Sensibilidade.R
# Analises de sensibilidade das decisoes metodologicas:
#   (a) SMOTE: os quatro modelos sao treinados novamente SEM SMOTE, sob o mesmo
#       protocolo de validacao cruzada e de busca de hiperparametros, e
#       comparados aos modelos com SMOTE quanto a discriminacao (AUC-ROC e teste
#       de DeLong pareado), a calibracao (probabilidade media, intercepto e
#       inclinacao de calibracao, escore de Brier) e ao desempenho no limiar de
#       triagem escolhido nas previsoes out-of-fold.
#   (b) Protocolo de avaliacao: os mesmos modelos, com os hiperparametros
#       selecionados na etapa 4, sao avaliados em 20 divisoes aleatorias treino/
#       teste sob tres protocolos:
#         1. correto (o deste trabalho): duplicatas removidas, imputacao,
#            padronizacao e SMOTE ajustados apenas no treino;
#         2. pre-processamento e SMOTE aplicados a base completa ANTES da divisao
#            (vazamento), com duplicatas removidas;
#         3. idem ao 2, com as duplicatas mantidas.
#       A comparacao mostra quanto o vazamento infla a acuracia e a AUC-ROC.
# =============================================================================
# [Fundamentação Teórica - 2.3.1 Vazamento de Dados (sec:fund_vazamento)] origens de vazamento
#   simuladas em (b): duplicatas, parametros de transformacao e SMOTE na base completa.
# [Fundamentação Teórica - 2.3.3 Desbalanceamento de Classes e SMOTE (sec:fund_smote)] efeito do SMOTE
#   sobre as probabilidades previstas, avaliado em (a).
# [Metodologia - 3.6.5 Analises de Sensibilidade (sec:sensibilidade)] este script.
source("UtilsPipeline.R")
suppressWarnings(suppressPackageStartupMessages({
  library(tidyverse)
  library(caret)
  library(pROC)
  library(smotefamily)
}))

log_section("ETAPA 7 - ANALISES DE SENSIBILIDADE")
t0 <- timer_start()
xgboost::xgb.set.config(verbosity = 0)
ensure_dirs(c("results", "plots"))

treino <- readRDS("data/df_proc.rds")
teste  <- readRDS("data/teste.rds")
nomes_modelos <- c("Regressao Logistica", "Random Forest", "XGBoost", "LightGBM")
modelos_com <- list(
  "Regressao Logistica" = readRDS("models/modelo_lr.rds"),
  "Random Forest"       = readRDS("models/modelo_rf.rds"),
  "XGBoost"             = readRDS("models/modelo_xgb.rds"),
  "LightGBM"            = readRDS("models/modelo_lgb.rds")
)
RECALL_ALVO <- 0.90
N_RANDOM    <- 30

prob_doente <- function(modelo, dados) predict(modelo, dados, type = "prob")[, "doente"]

# Mesmas regras da etapa 5: maior limiar que garante a sensibilidade-alvo nas
# previsoes out-of-fold; metricas de um vetor de classes previstas.
limiar_recall <- function(roc_o, alvo) {
  co <- coords(roc_o, "all", ret = c("threshold", "sensitivity", "specificity"))
  co <- co[is.finite(co$threshold) & co$sensitivity >= alvo, ]
  co[which.max(co$threshold), ]
}
sens_espec <- function(pred, real) {
  c(Sensibilidade  = mean(pred[real == "doente"] == "doente"),
    Especificidade = mean(pred[real == "saudavel"] == "saudavel"))
}
classe_no_limiar <- function(prob, limiar) {
  factor(ifelse(prob >= limiar, "doente", "saudavel"), levels = c("saudavel", "doente"))
}

# [Metodologia - 3.6.5 (sec:sensibilidade)] calibracao: probabilidade media x prevalencia
#   (calibracao geral), intercepto de calibracao (regressao logistica do desfecho
#   com o logito da probabilidade prevista como offset; ideal = 0), inclinacao de
#   calibracao (coeficiente do logito; ideal = 1) e escore de Brier (erro
#   quadratico medio das probabilidades; menor e melhor). Probabilidades limitadas
#   a [0,001; 0,999] para que o logito seja finito.
calibracao <- function(prob, real) {
  y  <- as.integer(real == "doente")
  lp <- qlogis(pmin(pmax(prob, 0.001), 0.999))
  c(Prob_media            = mean(prob),
    Prevalencia           = mean(y),
    Intercepto_calibracao = unname(coef(glm(y ~ 1, offset = lp, family = binomial))[1]),
    Inclinacao_calibracao = unname(coef(glm(y ~ lp, family = binomial))[2]),
    Brier                 = mean((prob - y)^2))
}

# =============================================================================
# (a) Modelos treinados sem SMOTE
# =============================================================================
log_subsection("(a) Modelos treinados sem SMOTE (mesmo protocolo de validacao cruzada)")
resumo_doente <- function(data, lev = NULL, model = NULL) {
  out <- twoClassSummary(data, lev = lev, model = model)
  setNames(out[c("ROC", "Spec", "Sens")], c("ROC", "Sens", "Spec"))
}
ctrl_sem <- trainControl(
  method          = "repeatedcv",
  number          = 5,
  repeats         = 3,
  classProbs      = TRUE,
  summaryFunction = resumo_doente,
  sampling        = NULL,            # sem balanceamento
  search          = "random",
  savePredictions = "final",
  verboseIter     = FALSE
)
treinar_sem <- function(nome, ...) {
  ti <- timer_start()
  set.seed(PIPELINE_SEED)            # mesmas particoes e mesmos sorteios da etapa 4
  modelo <- suppressWarnings(train(Diagnostico ~ ., data = treino, trControl = ctrl_sem, metric = "ROC", ...))
  bt <- modelo$bestTune
  if (!identical(names(bt), "parameter")) {
    log_info("Hiperparametros selecionados sem SMOTE - %s:", nome)
    log_kv(names(bt), as.character(unlist(bt)))
  }
  timer_end(ti, sprintf("Treino sem SMOTE (%s)", nome))
  modelo
}
xgboost::xgb.set.config(verbosity = 0)
modelos_sem <- list(
  "Regressao Logistica" = treinar_sem("Regressao Logistica", method = "glm", family = "binomial"),
  "Random Forest"       = treinar_sem("Random Forest", method = "rf", tuneLength = N_RANDOM, ntree = 500),
  "XGBoost"             = treinar_sem("XGBoost", method = "xgbTree", tuneLength = N_RANDOM, verbosity = 0),
  "LightGBM"            = treinar_sem("LightGBM", method = lightgbm_caret, tuneLength = N_RANDOM)
)

avaliar_versao <- function(modelo, nome, versao) {
  prob   <- prob_doente(modelo, teste)
  real   <- teste$Diagnostico
  roc_t  <- roc(real, prob, levels = c("saudavel", "doente"), direction = "<", quiet = TRUE)
  ic     <- ci.auc(roc_t, method = "delong")
  auc_cv <- modelo$results[rownames(modelo$bestTune), "ROC"]
  m05    <- sens_espec(predict(modelo, teste), real)            # regra de decisao padrao
  oof    <- modelo$pred
  roc_cv <- roc(oof$obs, oof$doente, levels = c("saudavel", "doente"), direction = "<", quiet = TRUE)
  lim    <- limiar_recall(roc_cv, RECALL_ALVO)
  m90    <- sens_espec(classe_no_limiar(prob, lim$threshold), real)
  cal    <- calibracao(prob, real)
  linha  <- data.frame(Modelo = nome, Versao = versao,
                       AUC_CV = auc_cv, AUC_teste = as.numeric(auc(roc_t)),
                       AUC_IC_inf = ic[1], AUC_IC_sup = ic[3],
                       Sens_padrao = m05[["Sensibilidade"]], Espec_padrao = m05[["Especificidade"]],
                       Limiar_triagem = lim$threshold,
                       Sens_triagem = m90[["Sensibilidade"]], Espec_triagem = m90[["Especificidade"]],
                       t(cal), row.names = NULL)
  list(prob = prob, roc = roc_t, linha = linha)
}

res_sens <- list(); probs_cal <- list()
for (nm in nomes_modelos) {
  com <- avaliar_versao(modelos_com[[nm]], nm, "Com SMOTE")
  sem <- avaliar_versao(modelos_sem[[nm]], nm, "Sem SMOTE")
  # [Fundamentação Teórica - 2.5.4 (sec:fund_delong)] DeLong pareado: mesmos pacientes de teste.
  p_dl <- roc.test(com$roc, sem$roc, method = "delong", paired = TRUE)$p.value
  res_sens[[nm]] <- bind_rows(com$linha, sem$linha) %>% mutate(p_DeLong_com_vs_sem = p_dl)
  probs_cal[[nm]] <- bind_rows(
    data.frame(Modelo = nm, Versao = "Com SMOTE", prob = com$prob),
    data.frame(Modelo = nm, Versao = "Sem SMOTE", prob = sem$prob)) %>%
    mutate(y = rep(as.integer(teste$Diagnostico == "doente"), 2))
}
tab_sens <- bind_rows(res_sens) %>% mutate(across(where(is.numeric), ~round(.x, 4)))
log_info("Com x sem SMOTE no conjunto de teste (AUC no teste com IC 95%% DeLong; AUC_CV = media na validacao cruzada):")
log_table(tab_sens %>% select(Modelo, Versao, AUC_CV, AUC_teste, AUC_IC_inf, AUC_IC_sup, p_DeLong_com_vs_sem), digits = 4)
log_info("Regra padrao e limiar de triagem (sensibilidade >= 90%% nas previsoes out-of-fold):")
log_table(tab_sens %>% select(Modelo, Versao, Sens_padrao, Espec_padrao, Limiar_triagem, Sens_triagem, Espec_triagem), digits = 4)
log_info("Calibracao (ideal: probabilidade media = prevalencia, intercepto = 0, inclinacao = 1; Brier menor e melhor):")
log_table(tab_sens %>% select(Modelo, Versao, Prob_media, Prevalencia, Intercepto_calibracao, Inclinacao_calibracao, Brier), digits = 4)
salvar_csv(tab_sens, "results/sensibilidade_sem_smote.csv")

# Grafico de calibracao por quintis da probabilidade prevista.
cal_df <- bind_rows(probs_cal) %>%
  group_by(Modelo, Versao) %>% mutate(Grupo = ntile(prob, 5)) %>%
  group_by(Modelo, Versao, Grupo) %>%
  summarise(Prevista = mean(prob), Observada = mean(y), .groups = "drop") %>%
  mutate(Modelo = rotulo_modelo(Modelo))
p_cal <- ggplot(cal_df, aes(Prevista, Observada, colour = Versao, shape = Versao)) +
  geom_abline(linetype = "dashed", colour = "grey60") +
  geom_line(linewidth = 0.6) +
  geom_point(size = 1.8) +
  facet_wrap(~Modelo, ncol = 2) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_x_continuous(breaks = seq(0, 1, 0.25)) + scale_y_continuous(breaks = seq(0, 1, 0.25)) +
  labs(x = "Probabilidade prevista (m\u00e9dia do quintil)", y = "Propor\u00e7\u00e3o observada de doentes",
       colour = NULL, shape = NULL) +
  tema_tcc()
salvar_plot(p_cal, "plots/calibracao_com_sem_smote.png", width = 13, height = 13)

# =============================================================================
# (b) Simulacao do efeito do protocolo de avaliacao
# =============================================================================
log_subsection("(b) Simulacao do efeito do protocolo de avaliacao (20 divisoes treino/teste)")
N_REP    <- 20
VARS_LOG <- c("Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
              "Alamine_Aminotransferase", "Aspartate_Aminotransferase")
protocolos <- c("Correto",
                "Pre-processamento e SMOTE antes da divisao",
                "Idem, com duplicatas mantidas")

# Mesma codificacao e transformacao log da etapa 2 (nao dependem de parametros estimados).
codificar <- function(df) {
  df$Gender      <- ifelse(df$Gender == "Male", 1, 0)
  df$Diagnostico <- factor(ifelse(df$Diagnostico == 1, "doente", "saudavel"), levels = c("saudavel", "doente"))
  for (v in VARS_LOG) df[[v]] <- log1p(df[[v]])
  df
}
df_raw       <- readRDS("data/df_raw.rds")
base_sem_dup <- codificar(distinct(df_raw))
base_com_dup <- codificar(df_raw)
log_info("Bases: %d pacientes sem duplicatas | %d com duplicatas", nrow(base_sem_dup), nrow(base_com_dup))

# Imputacao pela mediana e padronizacao, ajustadas no conjunto 'ref' e aplicadas a 'df'.
ajustar_preproc <- function(ref) {
  X   <- ref %>% select(-Diagnostico)
  med <- median(X$AG_Ratio, na.rm = TRUE)
  X$AG_Ratio[is.na(X$AG_Ratio)] <- med
  list(med = med, pp = preProcess(X, method = c("center", "scale")))
}
aplicar_preproc <- function(df, prm) {
  X <- df %>% select(-Diagnostico)
  X$AG_Ratio[is.na(X$AG_Ratio)] <- prm$med
  cbind(predict(prm$pp, X), Diagnostico = df$Diagnostico)
}
com_smote <- function(df) {
  r <- aplicar_smote(df %>% select(-Diagnostico), df$Diagnostico, K = 5)
  cbind(r$x, Diagnostico = r$y)
}
dividir <- function(df, semente) {
  set.seed(semente)
  idx <- createDataPartition(df$Diagnostico, p = 0.8, list = FALSE)
  list(treino = df[idx, ], teste = df[-idx, ])
}

# Modelo ajustado uma unica vez (sem nova busca), com os hiperparametros da etapa 4.
ctrl_fixo <- trainControl(method = "none", classProbs = TRUE)
ajustar_fixo <- function(nome, dados, semente) {
  grade <- modelos_com[[nome]]$bestTune
  set.seed(semente)
  suppressWarnings(switch(nome,
    "Regressao Logistica" = train(Diagnostico ~ ., data = dados, method = "glm", family = "binomial",
                                  trControl = ctrl_fixo),
    "Random Forest"       = train(Diagnostico ~ ., data = dados, method = "rf", ntree = 500,
                                  trControl = ctrl_fixo, tuneGrid = grade),
    "XGBoost"             = train(Diagnostico ~ ., data = dados, method = "xgbTree", verbosity = 0,
                                  trControl = ctrl_fixo, tuneGrid = grade),
    "LightGBM"            = train(Diagnostico ~ ., data = dados, method = lightgbm_caret,
                                  trControl = ctrl_fixo, tuneGrid = grade)))
}
avaliar_simples <- function(modelo, dados_teste) {
  real <- dados_teste$Diagnostico
  prob <- prob_doente(modelo, dados_teste)
  cls  <- predict(modelo, dados_teste)               # regra de decisao padrao de cada modelo
  c(Acuracia = mean(cls == real),
    AUC      = as.numeric(auc(roc(real, prob, levels = c("saudavel", "doente"), direction = "<", quiet = TRUE))),
    sens_espec(cls, real))
}

sim <- list()
ti  <- timer_start()
for (r in seq_len(N_REP)) {
  semente <- PIPELINE_SEED + r
  conjuntos <- list()
  # 1. Correto: divisao, depois imputacao/padronizacao e SMOTE so no treino.
  d   <- dividir(base_sem_dup, semente)
  prm <- ajustar_preproc(d$treino)
  tr  <- aplicar_preproc(d$treino, prm)
  te  <- aplicar_preproc(d$teste, prm)
  set.seed(semente); tr <- com_smote(tr)
  conjuntos[[1]] <- list(tr = tr, te = te)
  # 2. Pre-processamento e SMOTE na base completa, depois a divisao.
  b <- aplicar_preproc(base_sem_dup, ajustar_preproc(base_sem_dup))
  set.seed(semente); b <- com_smote(b)
  d <- dividir(b, semente)
  conjuntos[[2]] <- list(tr = d$treino, te = d$teste)
  # 3. Idem, sem remover as duplicatas.
  b <- aplicar_preproc(base_com_dup, ajustar_preproc(base_com_dup))
  set.seed(semente); b <- com_smote(b)
  d <- dividir(b, semente)
  conjuntos[[3]] <- list(tr = d$treino, te = d$teste)

  for (k in seq_along(protocolos)) {
    for (nm in nomes_modelos) {
      fit <- ajustar_fixo(nm, conjuntos[[k]]$tr, semente)
      m   <- avaliar_simples(fit, conjuntos[[k]]$te)
      sim[[length(sim) + 1]] <- data.frame(Repeticao = r, Protocolo = protocolos[k], Modelo = nm, t(m),
                                           n_teste = nrow(conjuntos[[k]]$te),
                                           n_saudaveis_teste = sum(conjuntos[[k]]$te$Diagnostico == "saudavel"),
                                           row.names = NULL)
    }
  }
  if (r %% 5 == 0) log_info("Divisoes concluidas: %d de %d", r, N_REP)
}
timer_end(ti, "Simulacao")

sim_df <- bind_rows(sim)
salvar_csv(sim_df %>% mutate(across(c(Acuracia, AUC, Sensibilidade, Especificidade), ~round(.x, 4))),
           "results/simulacao_vazamento.csv")
resumo_sim <- sim_df %>%
  mutate(Protocolo = factor(Protocolo, levels = protocolos)) %>%
  group_by(Protocolo, Modelo) %>%
  summarise(across(c(Acuracia, AUC, Sensibilidade, Especificidade), list(media = mean, dp = sd)),
            n_teste_medio = mean(n_teste), .groups = "drop") %>%
  arrange(Protocolo, Modelo)
log_info("Media e desvio-padrao nas %d divisoes:", N_REP)
log_table(resumo_sim %>% mutate(across(where(is.numeric), ~round(.x, 3))), digits = 3)
salvar_csv(resumo_sim %>% mutate(across(where(is.numeric), ~round(.x, 4))), "results/simulacao_vazamento_resumo.csv")

# Variabilidade da ordenacao dos modelos entre divisoes (protocolo correto).
maior_auc <- sim_df %>% filter(Protocolo == protocolos[1]) %>%
  group_by(Repeticao) %>% slice_max(AUC, n = 1, with_ties = FALSE) %>% ungroup() %>%
  count(Modelo, name = "Divisoes_com_maior_AUC")
log_info("Protocolo correto: numero de divisoes em que cada modelo obteve a maior AUC-ROC:")
log_table(maior_auc)
salvar_csv(maior_auc, "results/simulacao_maior_auc_por_divisao.csv")

p_sim <- sim_df %>%
  mutate(Protocolo = factor(Protocolo, levels = protocolos,
                            labels = c("Correto", "Pr\u00e9-processamento e\nSMOTE antes da divis\u00e3o",
                                       "Idem, com\nduplicatas mantidas")),
         Modelo = rotulo_modelo(Modelo)) %>%
  ggplot(aes(Acuracia, Protocolo)) +
  annotate("rect", xmin = 0.91, xmax = 0.94, ymin = -Inf, ymax = Inf, fill = "grey85") +
  geom_boxplot(width = 0.5, outlier.shape = NA, fill = "white", linewidth = 0.3) +
  geom_point(position = position_jitter(height = 0.12, width = 0, seed = PIPELINE_SEED),
             size = 0.9, alpha = 0.6) +
  facet_wrap(~Modelo, ncol = 2) +
  labs(x = sprintf("Acur\u00e1cia no conjunto de teste (%d divis\u00f5es)", N_REP), y = NULL) +
  tema_tcc()
salvar_plot(p_sim, "plots/simulacao_vazamento.png", width = 16, height = 10)

timer_end(t0, "Etapa 7")
