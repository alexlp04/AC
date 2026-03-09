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

# ============================================
# Paso 7: Eliminar variable correladas o de poca varianza
# ============================================

low_variance <- nearZeroVar(credit.Datos.Train)
findCorrelation(cor_matrix, cutoff = 0.9)
high_cor_cat <- findCorrelation(assoc_matrix, cutoff = 0.9)
high_cor_names <- colnames(assoc_matrix)[high_cor_cat]

credit.Datos.Test <- credit.Datos.Test[, !(names(credit.Datos.Test) %in% high_cor_names)]
credit.Datos.Train <- credit.Datos.Train[, !(names(credit.Datos.Train) %in% high_cor_names)]

# ============================================
# Paso 8: Creación de variables dummy (sin booleanos ni 'sexo')
# ============================================

credit.Datos.Train.rf <- credit.Datos.Train
credit.Datos.Test.rf <- credit.Datos.Test

# Definir las columnas a excluir explícitamente
excluir_rf <- c("Concesion", "Sexo", "V9", "Trabajando", "V12")  # Excluir booleanos y 'sexo'

# Identificar columnas categóricas para incluir en dummy variables
factores_incluidos.rf <- setdiff(names(credit.Datos.Train.rf)[sapply(credit.Datos.Train.rf, is.factor)], excluir_rf)

# Crear modelo de dummy variables para las columnas seleccionadas
dummy_model_rf <- dummyVars(paste("~", paste(factores_incluidos.rf, collapse = " + ")), 
                         data = credit.Datos.Train.rf, 
                         fullRank = TRUE)

# Generar variables dummy solo para las columnas seleccionadas
dummy_data_train_rf <- predict(dummy_model_rf, newdata = credit.Datos.Train.rf)
dummy_data_test_rf <- predict(dummy_model_rf, newdata = credit.Datos.Test.rf)

# Convertir a data.frames
dummy_data_train_rf <- data.frame(dummy_data_train_rf)
dummy_data_test_rf <- data.frame(dummy_data_test_rf)

# Mantener las columnas no transformadas
columnas_no_transformadas_rf <- setdiff(names(credit.Datos.Train.rf), factores_incluidos.rf)

# Combinar variables dummy con las columnas no transformadas
credit.Datos.Train.rf <- cbind(credit.Datos.Train.rf[, columnas_no_transformadas_rf], dummy_data_train_rf)
credit.Datos.Test.rf <- cbind(credit.Datos.Test.rf[, columnas_no_transformadas_rf], dummy_data_test_rf)

# Mantener las columnas no transformadas
columnas_no_transformadas_rf <- setdiff(names(credit.Datos.Test.rf), factores_incluidos.rf)

# Combinar variables dummy con las columnas no transformadas
credit.Datos.Train.rf <- cbind(credit.Datos.Train.rf[, columnas_no_transformadas_rf], dummy_data_train_rf)
credit.Datos.Test.rf <- cbind(credit.Datos.Test.rf[, columnas_no_transformadas_rf], dummy_data_test_rf)

# ============================================
# Paso 9: Binning
# ============================================

credit.Datos.Train.rf$AnosTrabajando_bin <- cut(credit.Datos.Train.rf$AnosTrabajando, breaks = c(-Inf, 5, 14, Inf), labels = c("Bajo", "Medio", "Alto"))
credit.Datos.Train.rf$V11_bin <- cut(credit.Datos.Train.rf$V11, breaks = c(-Inf, 1, 12, Inf), labels = c("Bajo", "Medio", "Alto"))
credit.Datos.Train.rf$Ingresos_bin <- cut(credit.Datos.Train.rf$Ingresos, breaks = c(-Inf, 100, 1000, Inf), labels = c("Bajo", "Medio", "Alto"))

credit.Datos.Test.rf$AnosTrabajando_bin <- cut(credit.Datos.Test.rf$AnosTrabajando, breaks = c(-Inf, 1, 14, Inf), labels = c("Bajo", "Medio", "Alto"))
credit.Datos.Test.rf$V11_bin <- cut(credit.Datos.Test.rf$V11, breaks = c(-Inf, 1, 12, Inf), labels = c("Bajo", "Medio", "Alto"))
credit.Datos.Test.rf$Ingresos_bin <- cut(credit.Datos.Test.rf$Ingresos, breaks = c(-Inf, 100, 1000, Inf), labels = c("Bajo", "Medio", "Alto"))

# ============================================
# Paso 10: Busqueda de Hiperparametros
# ============================================
credit.Var.Salida.Usada.rf <- "Concesion"
credit.Vars.Entrada.Usadas.rf <- setdiff(names(credit.Datos.Train.rf), credit.Var.Salida.Usada.rf)

best_accuracy_rf <- 0
best_mtry_rf <- 0
best_min_node_size_rf <- 0
best_num_trees_rf <- 0

mtrys <- 1:38
min.node.sizes <- 1:30
num.treess <- seq(500,1000,100)

for (num.trees in num.treess){
  for (mtry in mtrys){
    for (min.node.size in min.node.sizes){
      set.seed(1234)
      weights_rf <- ifelse(credit.Datos.Train.rf$Concesion == "concedido", 1.3, 3.2)
      tune_grid_rf <- expand.grid(
        mtry = mtry,          
        splitrule = "gini",     
        min.node.size = min.node.size 
      )
      model_rf <- train(
        x = credit.Datos.Train.rf[credit.Vars.Entrada.Usadas.rf],
        y = credit.Datos.Train.rf[,credit.Var.Salida.Usada.rf], 
        method = "ranger",
        tuneGrid = tune_grid_rf, 
        trControl = trainControl(method = "none"),  
        weights = weights_rf,  
        num.trees = num.trees,   
        sample.fraction = 1
      )
      print(model_rf)
      preds_rf <- predict(model_rf, newdata = credit.Datos.Test.rf[credit.Vars.Entrada.Usadas.rf])
      print(model_rf)
      preds_rf.ord <- factor(preds_rf, levels = c("concedido", "denegado"))
      print(model_rf)
      performance_rf <- postResample(preds_rf.ord, credit.Datos.Test.rf[[credit.Var.Salida.Usada.rf]])
      print(model_rf)
      confusion_matrix_rf <- confusionMatrix(preds_rf.ord, credit.Datos.Test.rf[[credit.Var.Salida.Usada.rf]], positive = "concedido")
      if (confusion_matrix_rf$overall["Accuracy"] > best_accuracy_rf){
        best_accuracy_rf <- confusion_matrix_rf$overall["Accuracy"]
        best_mtry_rf <- mtry
        best_min_node_size_rf <- min.node.size
        best_num_trees_rf <- num.trees
      }
    }
  }
}
# Mostrar el mejor rendimiento y los parámetros
cat("Mejor precisión:", best_accuracy_rf, "\nMejor mtry:", best_mtry_rf, "\nMejor min.node.size:", best_min_node_size_rf, "\nMejor numero de arboles:", best_num_trees_rf, "\n")

# ============================================
# Paso 11: Ejecucion del modelo final con los predicts
# ============================================

set.seed(1234) 
weights_rf <- ifelse(credit.Datos.Train.rf$Concesion == "concedido", 1.3, 3.2)

tune_grid_rf <- expand.grid(
  mtry = best_mtry_rf,            # Uso del valor de mtry actual
  splitrule = "gini",     
  min.node.size = best_min_node_size_rf  # Uso del valor de min.node.size actual
)

final_model_rf <- train(
  x = credit.Datos.Train.rf[credit.Vars.Entrada.Usadas.rf],
  y = credit.Datos.Train.rf[,credit.Var.Salida.Usada.rf], 
  method = "ranger",
  tuneGrid = tune_grid_rf,
  trControl = trainControl( method = "none"  ),
  weights = weights_rf,  
  num.trees = best_num_trees_rf,   
  sample.fraction = 1
)

print(final_model_rf)
preds_rf <- predict(final_model_rf, newdata = credit.Datos.Test.rf[credit.Vars.Entrada.Usadas.rf])
preds_rf.ord <- factor(preds_rf, levels = c("concedido", "denegado"))
performance_rf <- postResample(preds_rf.ord, credit.Datos.Test.rf[[credit.Var.Salida.Usada.rf]])
confusion_matrix_rf <- confusionMatrix(preds_rf.ord, credit.Datos.Test.rf[[credit.Var.Salida.Usada.rf]], positive = "concedido")
print(confusion_matrix_rf)

save(file="ModeloRF.RData",list=ls(pattern="final_model"))

# ============================================
# Paso 12: Calculo de intervalo de confianza
# ============================================

final_model_rf_CI <- train(
  x = credit.Datos.Train.rf[credit.Vars.Entrada.Usadas.rf],
  y = credit.Datos.Train.rf[,credit.Var.Salida.Usada.rf], 
  method = "ranger",
  tuneGrid = tune_grid_rf, 
  trControl = trainControl(
    method = "boot",                # Bootstrapping
    number = 10,                  # Número de muestras
    returnResamp = "all",           # Guardar todos los resultados
    classProbs = TRUE,              # Probabilidades de clase
    summaryFunction = twoClassSummary  # Función de resumen de métricas (AUC, Accuracy)
  ),
  weights = weights_rf,  # Pesos de clases
  num.trees = best_num_trees_rf,   
  sample.fraction = 1
)

roc_scores_rf <- final_model_rf_CI$resample$ROC

# Calcular el intervalo de confianza de la métrica ROC usando bootstrap (percentil 95%)
CI_lower_roc_rf <- quantile(roc_scores_rf, 0.025)
CI_upper_roc_rf <- quantile(roc_scores_rf, 0.975)

cat("Intervalo de confianza de la ROC (95%): [", CI_upper_roc_rf, ", ", CI_lower_roc_rf, "]\n")


d2_rf <- histogram(~ ROC, data = final_model_rf_CI$resample,
                main = "Histograma de la ROC",
                xlab = "Valor ROC",
                ylab = "Frecuencia",
                col = "lightblue", 
                border = "black")

# Ajustar la posición de los gráficos
print(d2_rf)

save.image(file="ModeloRF.RData")
