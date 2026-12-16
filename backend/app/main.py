from fastapi import FastAPI

app = FastAPI(
    title="Annam AI API",
    description="Meal demand forecasting and waste tracking for South Indian kitchens.",
    version="2.0.0",
)


@app.get("/")
def root():
    return {"name": "Annam AI API", "version": "2.0.0", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}
