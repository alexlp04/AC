library(caret)
library(VIM)
library(gridExtra)
library(ggplot2)
library(e1071)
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

# Contar valores NA por columna y por fila para entender su distribución
colSums(is.na(credit))
rowSums(is.na(credit))

# Eliminar filas con más de 1 valor faltante
na_count_rows <- rowSums(is.na(credit))
rows_with_multiple_na <- which(na_count_rows > 1)
credit <- credit[-rows_with_multiple_na, ]

# ============================================
# Paso 3: Conversión de columnas a los tipos adecuados
# ============================================

# Conversión de columnas numéricas
num__colsNB <- c(2, 3, 8, 11, 14, 15)
for (col in num__colsNB) {
  credit[[col]] <- as.double(credit[[col]])
}

# Renombrar columnas importantes
names(credit)[names(credit) == "V16"] <- "concesion"
names(credit)[names(credit) == "V1"] <- "sexo"

# Conversión a factores y asignar niveles
credit$concesion <- as.factor(credit$concesion)
levels(credit$concesion) <- c("denegado", "concedido")

credit$sexo <- as.factor(credit$sexo)
levels(credit$sexo) <- c("M", "H")

# Conversión de otras variables categóricas a factores
cat_cols <- c(4, 5, 6, 7, 9, 10, 12, 13)
for (col in cat_cols) {
  credit[[col]] <- as.factor(credit[[col]])
}

# ============================================
# Paso 4.1.1: Análisis monovariable de variables numéricas
# ============================================

# Visualización de histogramas para variables numéricas
hist_cols <- c("V2", "V3", "V8", "V11", "V14", "V15")
for (col in hist_cols) {
  hist(credit[[col]], breaks = 30, col = "lightblue", 
       main = paste("Histograma de", col),  xlab = col, prob = TRUE)
  abline(v = mean(credit[[col]], na.rm = TRUE), col = "blue", lwd = 2, lty = 2)  # Media
  abline(v = median(credit[[col]], na.rm = TRUE), col = "green", lwd = 2, lty = 2)  # Mediana
}

# Visualización de histogramas con densidad usando ggplot
library(ggplot2)
for (col in hist_cols){
  p <- ggplot(credit, aes(x = .data[[col]])) +
    geom_histogram(aes(y = ..density..), bins = 30, fill = "blue", alpha = 0.5) +
    geom_density(color = "red", lwd = 1.5) +
    labs(title = paste("Histograma con densidad personalizada de ",col), 
         x = "Valores", y = "Densidad") +    
    theme_minimal()
  print(p)
}

# Violin plots con boxplots para visualización de la distribución y los outliers
for (col in hist_cols) {
  p <- ggplot(credit, aes(x = "", y = .data[[col]])) +
    geom_violin(fill = "lightblue") +
    geom_boxplot(width = 0.2, fill = "lightgreen", outlier.color = "red") +
    labs(title = paste("Violin Plot con Boxplot de", col), x = "", y = "Valores") +
    theme_minimal()
  print(p)
}

# QQ-Plots para ver la normalidad de las distribuciones
for(col in hist_cols){
  qqnorm(credit[[col]], main = paste("QQ-Plot de ", col))
  qqline(credit[[col]], col = "red", lwd = 2)
}

# Gráficos de densidad Kernel para explorar la distribución de las variables
for (col in hist_cols){
  plot(density(na.omit(credit[[col]])), main = paste("Densidad Kernel de ", col), 
       col = "blue", lwd = 2, xlab = paste("Valores de ",col), ylab= "Densidad")
}

# Función de distribución acumulada (ECDF)
for (col in hist_cols){
  plot(ecdf(credit[[col]]), main = paste("Funcion de Distribución Acumulada (ECDF) de ", col), 
       col = "purple", lwd = 2)
}


# =========================================================
# Paso 4.1.2: Análisis monovariable de variables categoricas
# =========================================================
# Gráficos de barras para variables categóricas

cat_cols <- names(credit)[sapply(credit, is.factor)]
for (factor in cat_cols) {
  p = ggplot(credit, aes_string(x = factor)) +
    geom_bar(fill = "steelblue", color = "black") +
    theme_minimal()
  print(p)
}

# ============================================
# Paso 4.2.1: Análisis multivariable de variables numéricas
# ============================================

# Matriz de correlación para variables numéricas
cor_matrix <- cor(credit[, sapply(credit, is.numeric)], use = "complete.obs")
heatmap(cor_matrix, main = "Heatmap de Correlaciones")
print(cor_matrix)

# Análisis multivariable de las relaciones entre variables numéricas y la variable objetivo


# Configuración de tema
theme_set(theme_minimal())
plot_histograms <- function(data, target_col, variable_cols, bins = 30) {
  # Eliminar filas con NA o valores no finitos en las columnas de interés
  data_clean <- data[complete.cases(data[, c(target_col, variable_cols)]), ]
  
  plots <- lapply(variable_cols, function(var) {
    ggplot(data_clean, aes(x = !!sym(var), fill = !!sym(target_col))) +
      geom_histogram(aes(y = after_stat(density)), bins = bins, color = "grey", alpha = 0.3, position = "identity") +
      labs(title = paste("Histogram of", var, "by", target_col)) +
      theme_minimal()
  })
  return(plots)
}

# Generar histogramas por la variable objetivo
variable_cols <- c('V2', 'V3', 'V8', 'V11', 'V14', 'V15')
target_col <- 'concesion'
plots <- plot_histograms(credit, target_col, variable_cols)

# Análisis multivariable (gráficos de dispersión de las variables continuas)
library(GGally)
ggpairs(credit[, c("V2", "V3", "V8", "V11", "V14", "V15", "concesion")], 
        aes(color = concesion, alpha = 0.5)) + theme_minimal()

# ============================================
# Paso 4.2.2: Análisis multivariable de variables categoricas
# ============================================

cat_cols <- names(credit)[sapply(credit, is.factor)]
for (factor in cat_cols) {
  p = ggplot(credit, aes_string(x = factor)) +
    geom_bar(fill = "steelblue", color = "black") +
    theme_minimal()
  print(p)
}

# Calcular la matriz de asociaciones (Cramér's V) entre las variables categóricas
library(vcd)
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
credit.Datos.TrainNB <- credit[credit.trainIdx, ]
credit.Datos.TestNB <- credit[-credit.trainIdx, ]

# Eliminar filas con más de 1 valor faltante
na_count_rows <- rowSums(is.na(credit.Datos.TrainNB))
rows_with_multiple_na <- which(na_count_rows > 1)
credit.Datos.TrainNB <- credit.Datos.TrainNB[-rows_with_multiple_na, ]

# ============================================
# Paso 6: Imputación de valores faltantes
# ============================================

# Reemplazo de NA con la mediana en las columnas numéricas
mediana_V2 <- median(credit.Datos.TrainNB$V2, na.rm = TRUE)
credit.Datos.TrainNB$V2[is.na(credit.Datos.TrainNB$V2)] <- mediana_V2
credit.Datos.TestNB$V2[is.na(credit.Datos.TestNB$V2)] <- mediana_V2
medianaV14 <- median(credit.Datos.TrainNB$V14, na.rm = TRUE)
credit.Datos.TrainNB$V14[is.na(credit.Datos.TrainNB$V14)] <- medianaV14
credit.Datos.TestNB$V14[is.na(credit.Datos.TestNB$V14)] <- medianaV14
# Realizar imputación usando kNN en sexo

credit.Datos.TrainNB$sexo <- kNN(credit.Datos.TrainNB)$sexo
credit.Datos.TrainNB<- kNN(credit.Datos.TrainNB, variable = "sexo", k = 5)
credit.Datos.TrainNB$sexo_imp <- NULL

credit.Datos.TestNB$sexo <- kNN(credit.Datos.TestNB)$sexo
credit.Datos.TestNB<- kNN(credit.Datos.TestNB, variable = "sexo", k = 5)
credit.Datos.TestNB$sexo_imp <- NULL


# ============================================
# Paso 7: Eliminar variable correladas o de poca varianza
# ============================================


#low_variance <- nearZeroVar(credit.Datos.TrainNB)
#findCorrelation(cor_matrix, cutoff = 0.9)
high_cor_cat <- findCorrelation(assoc_matrix, cutoff = 0.9)
high_cor_names <- colnames(assoc_matrix)[high_cor_cat]

credit.Datos.TestNB <- credit.Datos.TestNB[, !(names(credit.Datos.TestNB) %in% high_cor_names)]
credit.Datos.TrainNB <- credit.Datos.TrainNB[, !(names(credit.Datos.TrainNB) %in% high_cor_names)]

# ============================================
# Paso 8: Creación de variables dummy (sin booleanos ni 'sexo')
# ============================================

#No necesario

# ============================================
# paso 8.1: Normalizacion de variables númericas
# ============================================
credit.Datos.TrainNB.Norm <- credit.Datos.TrainNB
num__colsNB <- names(credit)[sapply(credit, is.numeric)]  # Obtener nombres de columnas numéricas
for (var in num__colsNB) {
  print(paste("Sesgo de", var, ":", skewness(credit.Datos.TrainNB[[var]])))  # Usar [[ ]] para extraer vectores
  credit.Datos.TrainNB.Norm[[var]] <- sqrt(credit.Datos.TrainNB[[var]])
}

credit.Datos.TestNB.Norm <- credit.Datos.TestNB
for (var in num__colsNB) {
  print(paste("Sesgo de", var, ":", skewness(credit.Datos.TestNB[[var]])))  # Usar [[ ]] para extraer vectores
  credit.Datos.TestNB.Norm[[var]] <- sqrt(credit.Datos.TestNB[[var]])
}


for (col in num__colsNB) {
  hist(credit.Datos.TrainNB.Norm[[col]], breaks = 30, col = "lightblue", 
       main = paste("Histograma de", col),  xlab = col, prob = TRUE)
  abline(v = mean(credit.Datos.TrainNB.Norm[[col]], na.rm = TRUE), col = "blue", lwd = 2, lty = 2)  # Media
  abline(v = median(credit.Datos.TrainNB.Norm[[col]], na.rm = TRUE), col = "green", lwd = 2, lty = 2)  # Mediana
}

for (var in num__colsNB) {
  print(paste("Sesgo de", var, ":", skewness(credit.Datos.TrainNB.Norm[[var]])))  # Usar [[ ]] para extraer vectores
  
}

credit.Datos.TrainNB <- credit.Datos.TrainNB.Norm
credit.Datos.TestNB <- credit.Datos.TestNB.Norm

# ============================================
# Paso 8.2: Selección de características (incluyendo manejo automático de correlaciones)
# ============================================

# Seleccionar columnas numéricas
col_numNB <- c("V2","V3", "V8", "V11", "V14","V15")
credit_numericNB <- credit.Datos.TrainNB[, sapply(credit.Datos.TrainNB, is.numeric)]
credit_numericNB <- credit.Datos.TrainNB[col_numNB]

# Matriz de correlación
cor_matrix <- cor(credit_numericNB, use = "complete.obs")

# Identificar columnas con alta correlación

high_cor <- findCorrelation(cor_matrix, cutoff = 0.9)

# Obtener nombres de las columnas con alta correlación
high_cor_names <- colnames(cor_matrix)[high_cor]

# Mostrar columnas eliminadas (opcional)
print(paste("Columnas eliminadas por alta correlación:", paste(high_cor_names, collapse = ", ")))

# Eliminar columnas por nombre en ambos datasets
credit.Datos.TrainNB <- credit.Datos.TrainNB[, !(colnames(credit.Datos.TrainNB) %in% high_cor_names)]
credit.Datos.TestNB <- credit.Datos.TestNB[, !(colnames(credit.Datos.TestNB) %in% high_cor_names)]


# ============================================
# Paso 9: Entrenamiento de modelos (Random Forest como ejemplo)
# ============================================

set.seed(1234)

tune_gridNB <- expand.grid(
  laplace = c(0, 0.5, 1),    # Valores para laplace
  usekernel = c(TRUE, FALSE), # Usar kernel o no
  adjust = 1               # Ajuste fijo
)

model_naiveBayes <- train(concesion ~ ., 
                          data = credit.Datos.TrainNB, 
                          method = "naive_bayes", 
                          trControl = trainControl(method = "boot", number = 1000, 
                                                   returnResamp = "all", classProbs = TRUE, verboseIter = TRUE, 
                                                   summaryFunction = twoClassSummary),
                          tuneGrid = tune_gridNB
)

predsNB <- predict(model_naiveBayes, newdata = credit.Datos.TestNB)
print(predsNB)

confusionMatrix(predsNB, credit.Datos.TestNB$concesion, positive = "concedido")

postResample(predsNB, credit.Datos.TestNB$concesion)

# ============================================
# Paso 10: Evaluación del modelo
# ============================================

set.seed(1234)

final_tune_gridNB <- expand.grid(
    laplace = 0,
    usekernel =TRUE,
    adjust = 1
)

final_model_naiveBayes <- train(concesion ~ ., 
                          data = credit.Datos.TrainNB, 
                          method = "naive_bayes", 
                          trControl = trainControl(method = "boot", number = 1000, 
                                                   returnResamp = "all", classProbs = TRUE, verboseIter = TRUE, 
                                                   summaryFunction = twoClassSummary),
                          tuneGrid = final_tune_gridNB
)

predsNB_final <- predict(final_model_naiveBayes, newdata = credit.Datos.TestNB)
print(predsNB_final)

confusionMatrix(predsNB_final, credit.Datos.TestNB$concesion, positive = "concedido")

postResample(predsNB_final, credit.Datos.TestNB$concesion)

roc_scores_nb <- final_model_naiveBayes$resample$ROC

CI_lower_roc_nb <- quantile(roc_scores_nb, 0.025)
CI_upper_roc_nb <- quantile(roc_scores_nb, 0.975)

d2NB <- histogram(~ ROC, data = final_model_naiveBayes$resample,
                                 main = "Histograma de la ROC",
                                 xlab = "Valor ROC",
                                 ylab = "Frecuencia",
                                 col = "lightblue", 
                                 border = "black")

cat("Intervalo de confianza de la ROC (95%): [", CI_upper_roc_nb, ", ", CI_lower_roc_nb, "]\n")

print(d2NB)

save.image("ModeloNaiveBayes.RData")
