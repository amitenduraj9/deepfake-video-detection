from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes.upload  import router as upload_router
from routes.predict import router as predict_router

app = FastAPI(title="Deepfake Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

app.include_router(upload_router,  prefix="/api")
app.include_router(predict_router, prefix="/api")

@app.get("/")
def root():
    return {"message": "Deepfake Detection API is running ✅"}