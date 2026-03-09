# ============================================
# Paso 1: Cargar los datos y verificar estructura
# ============================================

# Cargar los datos
credit <- read.table("credit+approval/crx.data", header = FALSE, sep = ',')

# Inspeccionar las primeras filas y estructura de los datos
head(credit)
str(credit)

# ============================================
# Paso 2: Conversión de columnas a los tipos adecuados 
# ============================================
credit[credit == "?"] <- NA
names(credit)[names(credit) == "V1"] <- "Sexo"
names(credit)[names(credit) == "V2"] <- "Edad"
names(credit)[names(credit) == "V3"] <- "Deuda"
names(credit)[names(credit) == "V8"] <- "AñosTrabajando"
names(credit)[names(credit) == "V10"] <- "Trabajando"
names(credit)[names(credit) == "V15"] <- "Ingresos"
names(credit)[names(credit) == "V16"] <- "Concesion"


# Conversión de columnas numéricas
num_cols <- c("Edad", "Deuda", "AñosTrabajando", "V11", "V14", "Ingresos")
for (col in num_cols) {
  credit[[col]] <- as.double(credit[[col]])  # Convertir la columna a numérico
}

# Conversión de otras variables categóricas a factores
cat_cols <- c("Sexo", "V4", "V5", "V6", "V7", "V9", "Trabajando", "V12", "V13", "Concesion")
for (col in cat_cols) {
  credit[[col]] <- as.factor(credit[[col]])
}

# Conversión a factores y asignar niveles
levels(credit$Concesion) <- c("denegado", "concedido")
levels(credit$Sexo) <- c("M", "H")
levels(credit$Trabajando) <- c("Sí", "No")

# ============================================
# Paso 4.1.1: Análisis monovariable de variables numéricas
# ============================================

# Visualización de histogramas para variables numéricas
par(mfrow = c(3, 2)) 
for (col in num_cols) {
  hist(credit[[col]], breaks = 30, col = "lightblue", 
       main = paste("Histograma de", col),  xlab = col, prob = TRUE)
  abline(v = mean(credit[[col]], na.rm = TRUE), col = "blue", lwd = 2, lty = 2)  # Media
  abline(v = median(credit[[col]], na.rm = TRUE), col = "green", lwd = 2, lty = 2)  # Mediana
}

plots_V <- list()
for (col in num_cols) {
  clean_data <- na.omit(credit[[col]])
  p <- ggplot(data.frame(clean_data), aes(x = "", y = clean_data)) +
    geom_violin(fill = "lightblue") +
    geom_boxplot(width = 0.2, fill = "lightgreen", outlier.color = "red") +
    labs(title = paste("Violin Plot con Boxplot de", col), x = "", y = "Valores") +
    theme_minimal()
  plots_V[[col]] <- p
}
grid.arrange(grobs = plots_V, ncol = 2)

plots_QQ <- list()
for (col in num_cols) {
  clean_data <- na.omit(credit[[col]])
  p <- ggplot(data.frame(x = clean_data), aes(sample = x)) +
    stat_qq() +
    stat_qq_line(col = "red") +
    ggtitle(paste("QQ-Plot de", col)) +
    theme_minimal()
  plots_QQ[[col]] <- p
}

grid.arrange(grobs = plots_QQ, ncol = 2)


# =========================================================
# Paso 4.1.2: Análisis monovariable de variables categoricas
# =========================================================
# Gráficos de barras para variables categóricas
plots_bar <- list()
cat_cols <- names(credit)[sapply(credit, is.factor)]
for (factor in cat_cols) {
  p <- ggplot(credit, aes(x = !!sym(factor))) +  # Usamos !!sym() para la evaluación de las columnas
    geom_bar(fill = "steelblue", color = "black") +
    theme_minimal() +
    labs(title = paste("Distribución de", factor))
  
  plots_bar[[factor]] <- p
}
grid.arrange(grobs = plots_bar, ncol = 2)

# ============================================
# Paso 4.2.1: Análisis multivariable de variables numéricas
# ============================================

# Matriz de correlación para variables numéricas
cor_matrix <- cor(credit[, sapply(credit, is.numeric)], use = "complete.obs")
heatmap(cor_matrix, main = "Heatmap de Correlaciones")

# Análisis multivariable de las relaciones entre variables numéricas y la variable objetivo
library(gridExtra)


plots_AM <- list()
for (col in num_cols) {
  clean_data <- na.omit(data.frame(x = credit[[col]], Concesion = credit$Concesion))  # Asegurar un data.frame limpio
    p <- ggplot(clean_data, aes(x = x, fill = Concesion)) +
    geom_histogram(aes(y = after_stat(density)), bins = 30, color = "grey", alpha = 0.3, position = "identity") +
    labs(title = paste("Histogram of", col, "by Concesion"), x = col, y = "Density") +
    theme_minimal()
  plots_AM[[col]] <- p
}
grid.arrange(grobs = plots_AM, ncol = 1)

# ============================================
# Paso 4.2.2: Análisis multivariable de variables categoricas
# ============================================
library(ggplot2)
library(gridExtra)

plots_AMC <- list()
for (col in cat_cols) {
  clean_data <- na.omit(data.frame(x = credit[[col]], Concesion = credit$Concesion))  # Asegurar un data.frame limpio
  p <- ggplot(clean_data, aes(x = x, fill = Concesion)) +
    geom_bar(position = "dodge", color = "grey", alpha = 0.7) +  # Usa geom_bar para datos categóricos
    labs(title = paste("Bar Plot of", col, "by", target_col), x = col, y = "Count") +
    theme_minimal()
  plots_AMC[[col]] <- p
}
grid.arrange(grobs = plots_AMC, ncol = 2)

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

# =================================================
# Paso 5: Identificación de Outliers usando IQR
# =================================================

# Función para calcular outliers y mostrar filas
get_outliers <- function(col_name) {
  Q1 <- quantile(credit[[col_name]], 0.25, na.rm = TRUE)
  Q3 <- quantile(credit[[col_name]], 0.75, na.rm = TRUE)
  IQR <- Q3 - Q1
  lim_inf <- Q1 - 1.5 * IQR
  lim_sup <- Q3 + 1.5 * IQR
  outliers <- na.omit(credit[[col_name]][credit[[col_name]] < lim_inf | credit[[col_name]] > lim_sup])
  outlier_rows <- credit[credit[[col_name]] < lim_inf | credit[[col_name]] > lim_sup, ]
  return(outlier_rows)
}

# Identificar y mostrar filas con outliers para cada columna
outliers_V2_rows <- na.omit(get_outliers("V2"))
print(outliers_V2_rows)

outliers_V3_rows <- na.omit(get_outliers("V3"))
print(outliers_V3_rows)

outliers_V8_rows <- na.omit(get_outliers("V8"))
print(outliers_V8_rows)

outliers_V11_rows <- na.omit(get_outliers("V11"))
print(outliers_V11_rows)

outliers_V14_rows <- na.omit(get_outliers("V14"))
print(outliers_V14_rows)

outliers_V15_rows <- na.omit(get_outliers("V15"))
print(outliers_V15_rows)


# Función para calcular Z basado en IQR y eliminar valores extremos
remove_outliers <- function(cols) {
  for (col in cols) {
    median_col <- median(credit[[col]], na.rm = TRUE)
    Q1 <- quantile(credit[[col]], 0.25, na.rm = TRUE)
    Q3 <- quantile(credit[[col]], 0.75, na.rm = TRUE)
    IQR <- Q3 - Q1
    lim_inf <- Q1 - 1.5 * IQR
    lim_sup <- Q3 + 1.5 * IQR
    credit <- credit[credit[[col]] >= lim_inf & credit[[col]] <= lim_sup, ]
  }
  return(credit)
}

credit.without.ouliers <- remove_outliers(num_cols)


# =================================================
# Paso 6: Transformación logarítmica de las variables
# =================================================

# Aplicar transformación logarítmica a las variables
credit$V2 <- log(credit$V2)
credit$V14 <- log(credit$V14)
credit$V3 <- log(credit$V3)
credit$V8 <- log(credit$V8)

# Reemplazar valores infinitos con 0 después de la transformación
credit$V14[is.infinite(credit$V14)] <- 0
credit$V3[is.infinite(credit$V3)] <- 0
credit$V8[is.infinite(credit$V8)] <- 0

# Revisar resultados de las transformaciones
summary(credit$V2)
summary(credit$V14)
