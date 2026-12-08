import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

rng = np.random.default_rng(17)

area = rng.integers(50, 201, 100)
habitaciones = rng.integers(1, 5, 100)

precio = (
    10 + 0.45 * area + 4 * habitaciones
    + rng.normal(0, 5, 100)
)

datos = pd.DataFrame({
    "Area": area,
    "Habitaciones": habitaciones,
    "Precio": precio
})

X = datos[["Area", "Habitaciones"]]
y = datos["Precio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=17
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

mae = mean_absolute_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("DATOS DEL MODELO")
print(f"Total de viviendas: {len(datos)}")
print(f"Viviendas de entrenamiento: {len(X_train)}")
print(f"Viviendas de prueba: {len(X_test)}")

print("\nEVALUACION DEL MODELO")
print(f"Error absoluto medio: {mae:.2f} millones de colones")
print(f"Coeficiente de determinacion (R2): {r2:.4f}")
print(f"Variacion explicada: {r2 * 100:.2f}%")

resultados = pd.DataFrame({
    "Area": X_test["Area"],
    "Habitaciones": X_test["Habitaciones"],
    "Precio real": y_test,
    "Precio predicho": predicciones
})

resultados["Diferencia"] = abs(
    resultados["Precio real"] - resultados["Precio predicho"]
)

print("\nCOMPARACION DE RESULTADOS")
print(resultados.round(2).to_string(index=False))

nuevaVivienda = pd.DataFrame({
    "Area": [120],
    "Habitaciones": [3]
})

precioEstimado = modelo.predict(nuevaVivienda)[0]

print("\nPREDICCION DE UNA NUEVA VIVIENDA")
print("Area: 120 metros cuadrados")
print("Habitaciones: 3")
print(f"Precio estimado: {precioEstimado:.2f} millones de colones")

plt.scatter(
    y_test,
    predicciones,
    label="Viviendas de prueba"
)

limites = [
    min(y_test.min(), predicciones.min()),
    max(y_test.max(), predicciones.max())
]

plt.plot(
    limites,
    limites,
    "--",
    color="red",
    label="Prediccion perfecta"
)

plt.xlabel("Precio real simulado en millones de colones")
plt.ylabel("Precio predicho en millones de colones")
plt.title("Comparacion de precios de viviendas")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_caso3.png", dpi=300)
plt.show()
