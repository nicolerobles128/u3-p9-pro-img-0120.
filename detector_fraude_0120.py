import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Nicole Robles NC 0120
os.makedirs("datos", exist_ok=True)
np.random.seed(42)

# Generamos 100 transacciones: 80 normales y 20 fraudulentas (ocultas para el modelo)
monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)

monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

# Unimos todos los datos
montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0] * 80 + [1] * 20)  # 0 = Normal, 1 = Fraude

# Simulamos la realidad: ocultamos el 90% de las etiquetas asignandoles -1
etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]  # Solo 5 normales y 5 fraudes auditados
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    "Transaccion_ID": [f"TX-{i:03d}" for i in range(1, 101)],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})

df.to_csv("datos/transacciones.csv", index=False)
print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta_Conocida"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Normal (0)", 1: "Fraude (1)"}))

# Escalado de caracteristicas
X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Configuracion y entrenamiento semisupervisado:
# - Con threshold=0.99: exige 99% de seguridad para auto-etiquetar. Suele requerir mas iteraciones
#   (o detenerse antes si quedan casos ambiguos) y auto-etiqueta menos datos por ciclo, pero ofrece
#   mayor seguridad al reducir el riesgo de propagar pseudo-etiquetas erróneas.
# - Con threshold=0.60: exige 60% de seguridad. Suele completar el auto-etiquetado en menos
#   iteraciones al aceptar mas datos por ronda, pero disminuye la seguridad y aumenta el riesgo de
#   propagar etiquetas equivocadas en transacciones cercanas a la frontera.
umbral_confianza = 0.85  # Puedes cambiarlo a 0.99 o 0.60 para probar cada umbral
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=umbral_confianza,
    verbose=True
)

modelo_semisupervisado.fit(X_escalado, y_semi)

df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Legitima", 1: "FRAUDE DETECTADO"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())
print("\nEjemplos de fraudes descubiertos automaticamente:")
print(df[(df["Etiqueta_Conocida"] == -1) & (df["Prediccion_Final"] == 1)].head(5))

# Evaluacion de precision real frente a etiquetas_reales
precision_real = accuracy_score(etiquetas_reales, df["Prediccion_Final"])
print(f"\nPorcentaje de acierto real (threshold={umbral_confianza}): {precision_real * 100:.2f}%")

# Visualizacion de resultados
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Etiqueta_Conocida", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=90, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (90% Sin Etiquetar en Gris) 0120")
axes[0].set_xlabel("Hora del Dia (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transaccion ($ USD)")

sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Estado_Final", palette={"Legitima": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=90, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas) 0120")
axes[1].set_xlabel("Hora del Dia (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transaccion ($ USD)")

plt.tight_layout()
plt.show()

# Evaluador de transacciones en tiempo real por teclado
print("\n--- EVALUADOR DE TRANSACCIONES EN TIEMPO REAL ---")
try:
    monto_tx = float(input("Ingresa el monto de la transaccion en USD (ej. 2100): "))
    hora_tx = float(input("Ingresa la hora del dia de 0 a 24 (ej. 2.5): "))

    tx_nueva = pd.DataFrame([[monto_tx, hora_tx]], columns=["Monto_USD", "Hora_Dia"])
    tx_nueva_escalada = scaler.transform(tx_nueva)

    pred_tx = modelo_semisupervisado.predict(tx_nueva_escalada)[0]
    prob_fraude = modelo_semisupervisado.predict_proba(tx_nueva_escalada)[0][1] * 100

    if pred_tx == 1:
        print(f"TARJETA BLOQUEADA: Transaccion marcada como FRAUDE (probabilidad de fraude: {prob_fraude:.1f}%).")
    else:
        print(f"TARJETA APROBADA: Transaccion LEGITIMA (probabilidad de fraude: {prob_fraude:.1f}%).")
except ValueError:
    print("Entrada no valida. Ingresa valores numericos para el monto y la hora.")

print("programa realixado por Nicole Robles NC 0120")