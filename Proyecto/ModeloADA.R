library(caret)
library(VIM)
library(gridExtra)
library(ggplot2)
library(e1071)
library(adabag)
library(devtools)
#devtools::install_github("cran/fastAdaboost")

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
num_cols <- c(2, 3, 8, 11, 14, 15)
for (col in num_cols) {
  credit[[col]] <- as.double(credit[[col]])
}

# Renombrar columnas importantes
names(credit)[names(credit) == "V1"] <- "Sexo"
names(credit)[names(credit) == "V2"] <- "Edad"
names(credit)[names(credit) == "V3"] <- "Deuda"
names(credit)[names(credit) == "V8"] <- "AnosTrabajando"
names(credit)[names(credit) == "V10"] <- "Trabajando"
names(credit)[names(credit) == "V15"] <- "Ingresos"
names(credit)[names(credit) == "V16"]<-"Concesion"

# Conversión a factores y asignar niveles
credit$Concesion <- as.factor(credit$Concesion)
levels(credit$Concesion) <- c("denegado", "concedido")

credit$Sexo <- as.factor(credit$Sexo)
levels(credit$Sexo) <- c("M", "H")

# Conversión de otras variables categóricas a factores
cat_cols <- c(4, 5, 6, 7, 9, 10, 12, 13)
for (col in cat_cols) {
  credit[[col]] <- as.factor(credit[[col]])
}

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
mediana_V2 <- median(credit.Datos.Train$V2, na.rm = TRUE)
credit.Datos.Train$V2[is.na(credit.Datos.Train$V2)] <- mediana_V2
credit.Datos.Test$V2[is.na(credit.Datos.Test$V2)] <- mediana_V2
medianaV14 <- median(credit.Datos.Train$V14, na.rm = TRUE)
credit.Datos.Train$V14[is.na(credit.Datos.Train$V14)] <- medianaV14
credit.Datos.Test$V14[is.na(credit.Datos.Test$V14)] <- medianaV14


credit.Datos.Train$Sexo <- kNN(credit.Datos.Train)$Sexo
credit.Datos.Train<- kNN(credit.Datos.Train, variable = "Sexo", k = 5)
credit.Datos.Train$Sexo_imp <- NULL

# ============================================
# Paso 8: Creación de variables dummy (sin booleanos ni 'Sexo')
# ============================================
credit.Datos.Train_Ada <- credit.Datos.Train
credit.Datos.Test_Ada <- credit.Datos.Test
# Definir las columnas a excluir explícitamente
excluiar_ada <- c("Concesion", "Sexo", "V9", "Trabajando", "V12")   


# Identificar columnas categóricas para incluir en dummy variables
factores_incluidos_ada <- setdiff(names(credit.Datos.Train_Ada)[sapply(credit.Datos.Train_Ada, is.factor)], excluiar_ada)

# Crear modelo de dummy variables para las columnas seleccionadas
dummy_model_ada <- dummyVars(paste("~", paste(factores_incluidos_ada, collapse = " + ")), 
                         data = credit.Datos.Train_Ada, 
                         fullRank = TRUE)

# Generar variables dummy solo para las columnas seleccionadas
dummy_data_train_ada <- predict(dummy_model_ada, newdata = credit.Datos.Train_Ada)
dummy_data_test_ada <- predict(dummy_model_ada, newdata = credit.Datos.Test_Ada)

# Convertir a data.frames
dummy_data_train_ada <- data.frame(dummy_data_train_ada)
dummy_data_test_ada <- data.frame(dummy_data_test_ada)

# Mantener las columnas no transformadas
columnas_no_transformadas_ada <- setdiff(names(credit.Datos.Train_Ada), factores_incluidos_ada)

# Combinar variables dummy con las columnas no transformadas
credit.Datos.Train_Ada <- cbind(credit.Datos.Train_Ada[, columnas_no_transformadas_ada], dummy_data_train_ada)
credit.Datos.Test_Ada <- cbind(credit.Datos.Test_Ada[, columnas_no_transformadas_ada], dummy_data_test_ada)
# ============================================
# paso 8.1: Normalizacion de variables númericas
# ============================================
credit.Datos.Train_Ada.Norm <- credit.Datos.Train_Ada
num_cols <- names(credit)[sapply(credit, is.numeric)]  # Obtener nombres de columnas numéricas
for (var in num_cols) {
  print(paste("Sesgo de", var, ":", skewness(credit.Datos.Train_Ada[[var]])))  # Usar [[ ]] para extraer vectores
  credit.Datos.Train_Ada.Norm[[var]] <- sqrt(credit.Datos.Train_Ada[[var]])
}

for (col in num_cols) {
  hist(credit.Datos.Train_Ada.Norm[[col]], breaks = 30, col = "lightblue", 
       main = paste("Histograma de", col),  xlab = col, prob = TRUE)
  abline(v = mean(credit.Datos.Train_Ada.Norm[[col]], na.rm = TRUE), col = "blue", lwd = 2, lty = 2)  # Media
  abline(v = median(credit.Datos.Train_Ada.Norm[[col]], na.rm = TRUE), col = "green", lwd = 2, lty = 2)  # Mediana
}

for (var in num_cols) {
  print(paste("Sesgo de", var, ":", skewness(credit.Datos.Train_Ada.Norm[[var]])))  # Usar [[ ]] para extraer vectores
  
}

# ============================================
# Paso 8.2: Selección de características 
# ============================================

# Eliminar variables con baja varianza
low_variance <- nearZeroVar(credit.Datos.Train_Ada)
credit.Datos.Train_Ada <- credit.Datos.Train_Ada[, -low_variance]
credit.Datos.Test_Ada <- credit.Datos.Test_Ada[, -low_variance]

# Seleccionar columnas numéricas 
credit_numeric <- credit.Datos.Train_Ada[, sapply(credit.Datos.Train_Ada, is.numeric)]

# Matriz de correlación
cor_matrix <- cor(credit_numeric, use = "complete.obs")

# Identificar columnas con alta correlación
high_cor <- findCorrelation(cor_matrix, cutoff = 0.9)

# Obtener nombres de las columnas con alta correlación
high_cor_names <- colnames(cor_matrix)[high_cor]

# Mostrar columnas eliminadas (opcional)
print(paste("Columnas eliminadas por alta correlación:", paste(high_cor_names, collapse = ", ")))

# Eliminar columnas por nombre en ambos datasets
credit.Datos.Train_Ada <- credit.Datos.Train_Ada[, !(colnames(credit.Datos.Train_Ada) %in% high_cor_names)]
credit.Datos.Test_Ada <- credit.Datos.Test_Ada[, !(colnames(credit.Datos.Test_Ada) %in% high_cor_names)]

# ============================================
# Paso 9: Entrenamiento de modelos 
# ============================================
set.seed(1234)
useParallel<-TRUE # No lo usaremos en el tutorial
debugFile <- "salida.txt" # Poner una cadena si se quiere volvar a un fichero la salida de los procesos
if (useParallel) {
  require(doParallel)
  systemInfo<-Sys.info()
  logicalCores<-detectCores(logical=T)
  trueCores<-detectCores(logical=F)
  logCporTrueC=logicalCores/trueCores
  # No uses todos los cores de la m´aquina si vas a usar la consola o el GUI
  # deja siempre 1 libre o se queda calculando y no responde mientras al teclado
  workersToUse<-(trueCores-1)*logCporTrueC
  if (systemInfo["sysname"]=="Windows")
    require(foreach)
  if (is.null(debugFile))
    cl <- makeCluster(workersToUse)
  else
    cl<- makeCluster(workersToUse, outfile=debugFile)
  registerDoParallel(cl, cores=workersToUse)
}
# ============================================
# Paso 9.1: Busqueda de hiperparametors I
# ============================================
set.seed(1234)
credit.Var.Salida.Usada <- "Concesion"
credit.Vars.Entrada.Usadas.Ada <- setdiff(names(credit.Datos.Train_Ada), credit.Var.Salida.Usada)

grid_ada <- expand.grid(
  mfinal = seq(10, 500, 10),  # Número de iteraciones (5 a 500 en pasos de 5)
  maxdepth = c(1, 3, 4, 5, 6, 7,8) # Profundidad de los árboles
)

crossval_methods <- c("cv", "repeatedcv", "LGOCV", "boot", "boot632")
results_ada <- list()

for (method in crossval_methods) {
  cat("Evaluando método de validación cruzada:", method, "\n")
  
  # Configuración específica para métodos
  if (method == "repeatedcv") {
    tr_ctrl <- trainControl(method = method, number = 5, repeats = 3, verboseIter = TRUE)
  } else if (method == "LGOCV") {
    tr_ctrl <- trainControl(method = method, p = 0.75, number = 5, verboseIter = TRUE)
  } else {
    tr_ctrl <- trainControl(method = method, number = 5, verboseIter = TRUE)
  }
  
  model <- train(
    x = credit.Datos.Train_Ada[, credit.Vars.Entrada.Usadas.Ada],
    y = credit.Datos.Train_Ada[, credit.Var.Salida.Usada],
    method = "AdaBag",
    tuneGrid = grid_ada,
    trControl = tr_ctrl
  )
  
  # Guardar resultados
  results_ada[[method]] <- model
  print(model)
}
# ============================================
# Paso 9.2: Busqueda de hiperparametros II
# ============================================
set.seed(1234)
credit.Var.Salida.Usada <- "Concesion"
credit.Vars.Entrada.Usadas.Ada <- setdiff(names(credit.Datos.Train_Ada), credit.Var.Salida.Usada)

tuneGrid_ada <- expand.grid(
  mfinal = seq(5, 500, 5),  
  maxdepth = c(1,3,4,5,6,7 ) 
)

model_ada <- train(
  x = credit.Datos.Train_Ada[ , credit.Vars.Entrada.Usadas.Ada],  # Variables de entrada
  y = credit.Datos.Train_Ada[ , credit.Var.Salida.Usada],    # Variable de salida
  method = "AdaBag",
  tuneGrid = tuneGrid_ada,          
  trControl = trainControl(method = "cv", number = 5, verboseIter = TRUE), 
)

print(model_ada)
# ============================================
# Paso 9.3: Entrenamiento del modelo final
# ============================================
set.seed(1234)
final_ada <- train(
  x = credit.Datos.Train_Ada[ , credit.Vars.Entrada.Usadas.Ada],  # Variables de entrada
  y = credit.Datos.Train_Ada[ , credit.Var.Salida.Usada],    # Variable de salida
  method = "AdaBag",
  tuneGrid = expand.grid(mfinal = 20, maxdepth = 3),          
  trControl = trainControl(method = "none"),
)


# ============================================
# Paso 10: Intervalo de confianza 
# ============================================
set.seed(1234)
final_model_ada <- train(
  x = credit.Datos.Train_Ada[credit.Vars.Entrada.Usadas.Ada],
  y = credit.Datos.Train_Ada[,credit.Var.Salida.Usada], 
  method = "AdaBag",
  tuneGrid = expand.grid(mfinal = 20, maxdepth = 3),  
  trControl = trainControl(
    method = "boot",                # Bootstrapping
    number = 10,                  # Número de muestras
    returnResamp = "all",           # Guardar todos los resultados
    classProbs = TRUE,              # Probabilidades de clase
    summaryFunction = twoClassSummary  # Función de resumen de métricas (AUC, Accuracy)
  ),
)
print(final_model_ada)
roc_scores <- final_model_ada$resample$ROC

# Calcular el intervalo de confianza de la métrica ROC usando bootstrap (percentil 95%)
CI_lower_roc_ada <- quantile(roc_scores, 0.025)
CI_upper_roc_ada <- quantile(roc_scores, 0.975)

cat("Intervalo de confianza de la ROC (95%): [", CI_lower_roc_ada, ", ", CI_upper_roc_ada, "]\n")

d1_ada <- densityplot(~ ROC, data = final_model_ada$resample,
                  main = "",
                  xlab = "",
                  ylab = "idad",
                  col = "blue", 
                  lwd = 2)

# Crear el histograma
d2_ada <- histogram(~ ROC, data = final_model_ada$resample,
                main = "Histograma de la ROC",
                xlab = "Valor ROC",
                ylab = "Frecuencia",
                col = "lightblue", 
                border = "black")

# Ajustar la posición de los gráficos
print(d2_ada, position = c(0, 0, 0.5, 1), more = TRUE)  # Histograma a la izquierda
print(d1_ada, position = c(0, 0, 0.5, 1))  # Densidad a la derecha

# para parar el uso de paralelo
if (useParallel) {
  require(doParallel)
  stopImplicitCluster()
  stopCluster(cl)
  registerDoSEQ()
}
# ============================================
# Paso 10: Predictores y matriz de confusion
# ============================================
preds_ada <- predict(final_ada, newdata = credit.Datos.Test_Ada[credit.Vars.Entrada.Usadas.Ada])
preds_ada.ord <-factor(preds_ada, c("concedido", "denegado"))
preds_ada.Probs <-predict(final_ada, newdata = credit.Datos.Test_Ada[credit.Vars.Entrada.Usadas.Ada], type = "prob")

postResample(preds_ada, credit.Datos.Test_Ada[[credit.Var.Salida.Usada]])
caret::confusionMatrix(preds_ada, credit.Datos.Test_Ada[[credit.Var.Salida.Usada]], positive = "concedido")
#save.image(file = "ModeloADA.RData")
