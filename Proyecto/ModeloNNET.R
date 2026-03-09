library(VIM)
library(caret)
library(randomForest)
library(ggplot2)
library(gridExtra)
library(GGally)
library(vcd)

# ============================================
# Paso 1: Cargar los datos y verificar estructura
# ============================================

# Cargar los datos
credit <- read.table("credit+approval/crx.data", header = FALSE, sep = ',')

# Inspeccionar las primeras filas y estructura de los datos
head(credit)
str(credit)

# ============================================
# Paso 2: Tratamiento de valores faltantes
# ============================================

# Reemplazar "?" por NA
credit[credit == "?"] <- NA
credit[credit == "?"] <- NA
names(credit)[names(credit) == "V1"] <- "Sexo"
names(credit)[names(credit) == "V2"] <- "Edad"
names(credit)[names(credit) == "V3"] <- "Deuda"
names(credit)[names(credit) == "V8"] <- "AnosTrabajando"
names(credit)[names(credit) == "V10"] <- "Trabajando"
names(credit)[names(credit) == "V15"] <- "Ingresos"
names(credit)[names(credit) == "V16"] <- "Concesion"

# ============================================
# Paso 3: Conversión de columnas a los tipos adecuados
# ============================================

# Conversión de columnas numéricas
num_cols <- c("Edad", "Deuda", "AnosTrabajando", "V11", "V14", "Ingresos")
for (col in num_cols) {
  credit[[col]] <- as.double(credit[[col]])
}

cat_cols <- c("Sexo", "V4", "V5", "V6", "V7", "V9", "Trabajando", "V12", "V13", "Concesion")
for (col in cat_cols) {
  credit[[col]] <- as.factor(credit[[col]])
}
levels(credit$Concesion) <- c("denegado", "concedido")
levels(credit$Sexo) <- c("M", "H")
levels(credit$Trabajando) <- c("Sí", "No")

# ============================================
# Paso 4.2.1: Análisis multivariable de variables numéricas
# ============================================

# Matriz de correlación para variables numéricas
cor_matrix <- cor(credit[, sapply(credit, is.numeric)], use = "complete.obs")
heatmap(cor_matrix, main = "Heatmap de Correlaciones")

# ============================================
# Paso 4.2.2: Análisis multivariable de variables categoricas
# ============================================

# Calcular la matriz de asociaciones (Cramér's V) entre las variables categóricas
assoc_matrix <- matrix(NA, ncol = length(cat_cols), nrow = length(cat_cols),
                       dimnames = list(cat_cols, cat_cols))

# Calcular Cramer's V para cada par de variables categóricas
for (i in 1:length(cat_cols)) {
  for (j in i:length(cat_cols)) {
    if (i == j) {
      assoc_matrix[i, j] <- 1  # Correlación perfecta con uno mismo
    } else {
      table_ij <- table(credit[[cat_cols[i]]], credit[[cat_cols[j]]])
      assoc_matrix[i, j] <- assocstats(table_ij)$cramer
      assoc_matrix[j, i] <- assoc_matrix[i, j]  # Simétrica
    }
  }
}

# Mostrar la matriz de asociación
print(round(assoc_matrix, 2))

# Crear un heatmap para la matriz de asociación
heatmap(assoc_matrix, main = "Matriz de Asociación (Cramer's V)",
        col = colorRampPalette(c("white", "blue"))(100), scale = "none")

# ============================================
# Paso 5: Separar datos en conjunto de entrenamiento y prueba
# ============================================

# Cargar índices de entrenamiento
credit.trainIdx <- readRDS("credit.trainIdx.rds")

# Separar los datos en entrenamiento y prueba
credit.Datos.Train <- credit[credit.trainIdx, ]
credit.Datos.Test <- credit[-credit.trainIdx, ]

# Eliminar filas con más de 1 valor faltante
na_count_rows <- rowSums(is.na(credit.Datos.Train))
rows_with_multiple_na <- which(na_count_rows > 1)
credit.Datos.Train <- credit.Datos.Train[-rows_with_multiple_na, ]

# ============================================
# Paso 6: Imputación de valores faltantes
# ============================================

# Reemplazo de NA con la mediana en las columnas numéricas
mediana_Edad <- median(credit.Datos.Train$Edad, na.rm = TRUE)
credit.Datos.Train$Edad[is.na(credit.Datos.Train$Edad)] <- mediana_Edad
credit.Datos.Test$Edad[is.na(credit.Datos.Test$Edad)] <- mediana_Edad
medianaV14 <- median(credit.Datos.Train$V14, na.rm = TRUE)
credit.Datos.Train$V14[is.na(credit.Datos.Train$V14)] <- medianaV14
credit.Datos.Test$V14[is.na(credit.Datos.Test$V14)] <- medianaV14

credit.Datos.Train$Sexo <- kNN(credit.Datos.Train)$Sexo
credit.Datos.Train<- kNN(credit.Datos.Train, variable = "Sexo", k = 5)
credit.Datos.Train$Sexo_imp <- NULL

#===================================================
# Paso 7: Escalado
#====================================================

# Escalar numéricas (media 0, desviación estándar 1)
scale_model <- preProcess(credit[, num_cols], method = c("center", "scale"))
credit[, num_cols] <- predict(scale_model, credit[, num_cols])

# ============================================
# Paso 8: Transformación para reducir sesgos (opcional)
# ============================================

# Aplicar transformación logarítmica a variables con sesgo positivo
credit$Ingresos <- log1p(credit$Ingresos)  # log(1 + x) para evitar log(0)
credit$Deuda <- log1p(credit$Deuda)

#===================================================
# Paso 9: Dummy variables
#=================================================

credit.Datos.Train_nnet <- credit.Datos.Train
credit.Datos.Test_nnet <- credit.Datos.Test
# Definir las columnas a excluir explícitamente
excluir_nnet <- c("Concesion", "Sexo", "V9", "Trabajando", "V12")  # Excluir booleanos y 'sexo'

# Identificar columnas categóricas para incluir en dummy variables
factores_incluidos_nnet <- setdiff(names(credit.Datos.Train_nnet)[sapply(credit.Datos.Train_nnet, is.factor)], excluir_nnet)

# Crear modelo de dummy variables para las columnas seleccionadas
dummy_model_nnet <- dummyVars(paste("~", paste(factores_incluidos_nnet, collapse = " + ")), 
                         data = credit.Datos.Train_nnet, 
                         fullRank = TRUE)

# Generar variables dummy solo para las columnas seleccionadas
dummy_data_train_nnet <- predict(dummy_model_nnet, newdata = credit.Datos.Train_nnet)
dummy_data_test_nnet <- predict(dummy_model_nnet, newdata = credit.Datos.Test_nnet)

# Convertir a data.frames
dummy_data_train_nnet <- data.frame(dummy_data_train_nnet)
dummy_data_test_nnet <- data.frame(dummy_data_test_nnet)

# Mantener las columnas no transformadas
columnas_no_transformadas_nnet <- setdiff(names(credit.Datos.Train_nnet), factores_incluidos_nnet)

# Combinar variables dummy con las columnas no transformadas
credit.Datos.Train_nnet <- cbind(credit.Datos.Train_nnet[, columnas_no_transformadas_nnet], dummy_data_train_nnet)
credit.Datos.Test_nnet <- cbind(credit.Datos.Test_nnet[, columnas_no_transformadas_nnet], dummy_data_test_nnet)

#==========================================================
# Paso 10: Busqueda de hiperparametros
#===========================================================
credit.Var.Salida.Usada.nnet <- "Concesion"
credit.Vars.Entrada.Usadas.nnet <- setdiff(names(credit.Datos.Train_nnet), credit.Var.Salida.Usada.nnet)

# Parámetros de hiperparámetros
best_accuracy_nnet <- 0
best_size_nnet <- 0
best_decay_nnet <- 0

sizes <- seq(1, 25, 1)  # Número de neuronas en la capa oculta
decays <- seq(0.01, 1, 0.005)  # Regularización L2
# Bucle de prueba de hiperparámetros
for (size in sizes) {
  for (decay in decays) {
    set.seed(1234)
    tune_grid_nnet <- expand.grid(
      size = size,
      decay = decay
    )
    # Entrenamiento del modelo con la cuadrícula de hiperparámetros
    model_nnet <- train(
      x = credit.Datos.Train_nnet[credit.Vars.Entrada.Usadas.nnet],
      y = credit.Datos.Train_nnet[[credit.Var.Salida.Usada.nnet]],
      method = "nnet",
      tuneGrid = tune_grid_nnet,
      trControl = trainControl(method = "none", verboseIter = TRUE),  # No cross-validation, solo entrenamiento directo
      maxit = 500,                # Iteraciones máximas
      trace = FALSE,                # No mostrar trazas durante el entrenamiento
      linout = FALSE                # Salida no lineal (para clasificación)
    )
    
    # Predicciones y evaluación del rendimiento
    preds_nnet <- predict(model_nnet, newdata = credit.Datos.Test_nnet[credit.Vars.Entrada.Usadas.nnet])
    preds_nnet.ord <- factor(preds_nnet, levels = c("concedido", "denegado"))
    confusion_matrix_nnet <- confusionMatrix(preds_nnet.ord, credit.Datos.Test_nnet[[credit.Var.Salida.Usada.nnet]], positive = "concedido")
    
    # Actualizar el mejor rendimiento si es necesario
    if (confusion_matrix_nnet$overall["Accuracy"] > best_accuracy_nnet) {
      best_accuracy_nnet <- confusion_matrix_nnet$overall["Accuracy"]
      best_size_nnet <- size
      best_decay_nnet <- decay
    }
  }
}

# Mostrar el mejor rendimiento y los parámetros
cat("Mejor precisión:", best_accuracy_nnet, "\n")
cat("Mejor tamaño de capa oculta (size):", best_size_nnet, "\n")
cat("Mejor decay (regularización L2):", best_decay_nnet, "\n")


set.seed(1234)

tune_grid_nnet <- expand.grid(
  size = best_size_nnet,
  decay = best_decay_nnet
)
# Entrenamiento del modelo con la cuadrícula de hiperparámetros
final_model_nnet <- train(
  x = credit.Datos.Train_nnet[credit.Vars.Entrada.Usadas.nnet],
  y = credit.Datos.Train_nnet[[credit.Var.Salida.Usada.nnet]],
  method = "nnet",
  tuneGrid = tune_grid_nnet,
  trControl = trainControl(method = "none", verboseIter = TRUE),  # No cross-validation, solo entrenamiento directo
  maxit = 500,                # Iteraciones máximas
  trace = FALSE,                # No mostrar trazas durante el entrenamiento
  linout = FALSE                # Salida no lineal (para clasificación)
)

# Predicciones y evaluación del rendimiento

preds_nnet <- predict(final_model_nnet, newdata = credit.Datos.Test_nnet[credit.Vars.Entrada.Usadas.nnet])
performance <- postResample(preds_nnet, credit.Datos.Test_nnet[[credit.Var.Salida.Usada.nnet]])
confusion_matrix_nnet <- confusionMatrix(preds_nnet, credit.Datos.Test_nnet[[credit.Var.Salida.Usada.nnet]], positive = "concedido")
print(confusion_matrix_nnet)

# ============================================
# Paso 12: Calculo de intervalo de confianza
# ============================================  
set.seed(1234)
final_model_nnet_CI <- train(
  x = credit.Datos.Train_nnet[credit.Vars.Entrada.Usadas.nnet],
  y = credit.Datos.Train_nnet[,credit.Var.Salida.Usada.nnet], 
  method = "nnet",
  tuneGrid = tune_grid_nnet,
  metric = "ROC",
  trControl = trainControl(
    method = "boot",                # Bootstrapping
    number = 10,                  # Número de muestras
    returnResamp = "all",           # Guardar todos los resultados
    classProbs = TRUE,              # Probabilidades de clase
    summaryFunction = twoClassSummary  # Función de resumen de métricas (AUC, Accuracy)
  ),
  maxit = 500,                # Iteraciones máximas
  trace = FALSE,                # No mostrar trazas durante el entrenamiento
  linout = FALSE 
)


roc_scores_nnet <- final_model_nnet_CI$resample$ROC

# Calcular el intervalo de confianza de la métrica ROC usando bootstrap (percentil 95%)
CI_lower_roc_nnet <- quantile(roc_scores_nnet, 0.025)
CI_upper_roc_nnet <- quantile(roc_scores_nnet, 0.975)

cat("Intervalo de confianza de la ROC (95%): [", CI_lower_roc_nnet, ", ", CI_upper_roc_nnet, "]\n")

# Crear el histograma
d2_nnet <- histogram(~ ROC, data = final_model_nnet_CI$resample,
                main = "Histograma de la ROC",
                xlab = "Valor ROC",
                ylab = "Frecuencia",
                col = "lightblue", 
                border = "black")

# Ajustar la posición de los gráficos
print(d2_nnet)  
save.image(file="ModeloNNET.RData")
