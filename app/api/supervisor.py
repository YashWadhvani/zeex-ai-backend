"""Supervisor performance intelligence dashboard endpoint."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_performance_service
from app.models.database import get_db
from app.models.schemas import APIResponse, SupervisorDashboardData
from app.services.performance_service import PerformanceService

router = APIRouter(prefix="/api/supervisor", tags=["Supervisor"])


@router.get(
    "/dashboard",
    response_model=APIResponse[SupervisorDashboardData],
    summary="Retrieve supervisor performance intelligence dashboard",
    description=(
        "Aggregates representative visit scores, repeated missed checklist activities, "
        "coaching recommendations, and implementation tracking. Simulated POC records "
        "are clearly labeled with is_simulated=true and can be toggled via include_simulated."
    ),
)
def get_supervisor_dashboard(
    include_simulated: bool = Query(
        default=True,
        description="Include clearly labeled simulated POC records alongside live visits.",
    ),
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[SupervisorDashboardData]:
    dashboard = performance_service.get_supervisor_dashboard(
        db,
        include_simulated=include_simulated,
    )
    return APIResponse(
        success=True,
        message="Supervisor dashboard retrieved.",
        data=dashboard,
    )
