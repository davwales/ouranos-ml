from fastapi import APIRouter

from ouranos_ml.features.plutus.forecast.endpoint import register as register_forecast
from ouranos_ml.features.plutus.model_info.endpoint import register as register_model_info

plutus_router = APIRouter(prefix="/plutus")
register_forecast(plutus_router)
register_model_info(plutus_router)
