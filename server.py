from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import numpy as np, pickle, io, matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.inspection import DecisionBoundaryDisplay
from pathlib import Path

app = FastAPI(title="Random Forest Classifier API", version="1.0.0")

MODEL_PATH = Path("models/rf_model.pkl")
if not MODEL_PATH.exists():
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH.resolve()}")
model = pickle.load(MODEL_PATH.open("rb"))

class InputData(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(data: InputData):
    try:
        pred = model.predict(np.array(data.features).reshape(1, -1))[0]
        name = 'setosa' if int(pred) == 0 else 'versicolor'
        return {"prediction": str(pred) + " " + name, "features": data.features}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/plot")
def plot_boundary():
    iris = load_iris(as_frame=True)
    X = iris.data[["petal length (cm)", "petal width (cm)"]]
    y = iris.target
    mask = y.isin([0, 1])
    X, y = X[mask], y[mask]

    fig, ax = plt.subplots(figsize=(6, 4))
    DecisionBoundaryDisplay.from_estimator(model, X, response_method="predict", cmap="Set3", alpha=0.6, 
                                           ax=ax, xlabel="petal length (cm)", ylabel="petal width (cm)")
    colors = {0: "blue", 1: "orange"}
    for c, color in colors.items():
        ax.scatter(X.iloc[:, 0][y == c], X.iloc[:, 1][y == c], c=color, label=iris.target_names[c], edgecolor="k", s=50)
    ax.legend(loc="lower right")
    ax.set_title("Decision Boundary - Random Forest")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")