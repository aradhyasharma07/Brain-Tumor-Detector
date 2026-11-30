
import os
import uuid
from threading import Lock
from datetime import datetime, timezone
from typing import Any

from fastapi import (
    APIRouter,
    File,
    UploadFile,
    HTTPException,
    status,
    Depends,
    Response,
    Query
)

from services.validation_service import MriValidationService
from services.pdf_service import PdfReportService
from schemas.prediction_schema import PredictionResponse


router = APIRouter(
    prefix="/api/v1",
    tags=["Inference"]
)


# Select inference engine using an environment variable.
# Preserve PyTorch as the default for backward compatibility.
INFERENCE_ENGINE = os.getenv(
    "INFERENCE_ENGINE",
    "pytorch"
).strip().lower()


if INFERENCE_ENGINE not in {"pytorch", "onnx"}:
    raise ValueError(
        "Invalid INFERENCE_ENGINE. "
        "Supported values are 'pytorch' and 'onnx'."
    )


_inference_service = None
_inference_lock = Lock()


def get_inference_service() -> Any:
    """
    Lazily initialize the selected inference engine.

    Only import the selected implementation to avoid
    loading PyTorch when ONNX Runtime is being used.
    """

    global _inference_service

    if _inference_service is None:

        with _inference_lock:

            if _inference_service is None:

                if INFERENCE_ENGINE == "onnx":

                    from services.onnx_inference_service import (
                        OnnxInferenceService
                    )

                    _inference_service = OnnxInferenceService()

                else:

                    from services.inference_service import (
                        InferenceService
                    )

                    _inference_service = InferenceService()

                print(
                    f"Active inference engine: "
                    f"{INFERENCE_ENGINE.upper()}"
                )

    return _inference_service


@router.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict_mri(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(
        default=True,
        description="Whether to include Grad-CAM overlay heatmap"
    ),
    service: Any = Depends(get_inference_service)
):
    """
    Accepts an MRI image upload, performs multi-layer
    validation and ResNet50 inference, and returns
    classification probabilities and optional Grad-CAM.

    MRI validation uses heuristic screening and does not
    establish clinical authenticity or diagnostic validity.
    """

    filename = file.filename or ""

    # 1. Read uploaded image bytes
    try:

        contents = await file.read()

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    # 2. Multi-stage MRI validation
    is_valid, validation_error, pil_image = (
        MriValidationService.validate_upload(
            image_bytes=contents,
            filename=filename
        )
    )

    if not is_valid:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=validation_error
        )

    # 3. Run selected inference engine
    try:

        result = service.predict_pil(
            pil_image,
            validate=True,
            include_gradcam=include_gradcam
        )

    except ValueError as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "An unexpected error occurred "
                f"during model inference: {str(e)}"
            )
        )

    prediction_id = (
        f"PRED-{uuid.uuid4().hex[:8].upper()}"
    )

    return PredictionResponse(
        status="success",
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        class_index=result["class_index"],
        probabilities=result["probabilities"],
        class_scores=result.get("class_scores"),
        gradcam_image=result.get("gradcam_image"),
        prediction_id=prediction_id,
        timestamp=datetime.now(
            timezone.utc
        ).isoformat()
    )


@router.post("/gradcam")
async def generate_gradcam_overlay(
    file: UploadFile = File(...),
    service: Any = Depends(get_inference_service)
):
    """
    Returns the Grad-CAM visualization for an MRI
    upload that passes the existing validation checks.
    """

    filename = file.filename or ""

    try:

        contents = await file.read()

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    is_valid, validation_error, pil_image = (
        MriValidationService.validate_upload(
            image_bytes=contents,
            filename=filename
        )
    )

    if not is_valid:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=validation_error
        )

    try:

        result = service.predict_pil(
            pil_image,
            validate=True,
            include_gradcam=True
        )

    except ValueError as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating Grad-CAM: {str(e)}"
        )

    if not result.get("gradcam_image"):

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Grad-CAM visualization could not "
                "be generated for this scan."
            )
        )

    return {
        "status": "success",
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "gradcam_image": result["gradcam_image"]
    }


@router.post("/report")
@router.post("/generate-report")
async def generate_pdf_report(
    file: UploadFile = File(...),
    service: Any = Depends(get_inference_service)
):
    """
    Performs server-side validation and inference
    and returns a downloadable research PDF report.
    """

    filename = file.filename or ""

    # 1. Read uploaded bytes
    try:

        contents = await file.read()

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    # 2. Multi-stage validation
    is_valid, validation_error, pil_image = (
        MriValidationService.validate_upload(
            image_bytes=contents,
            filename=filename
        )
    )

    if not is_valid:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=validation_error
        )

    # 3. Server-side inference
    try:

        result = service.predict_pil(
            pil_image,
            validate=True,
            include_gradcam=True
        )

    except ValueError as e:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Model inference failed during "
                f"report generation: {str(e)}"
            )
        )

    # 4. Generate PDF report
    report_id = (
        f"REP-{uuid.uuid4().hex[:8].upper()}"
    )

    try:

        pdf_bytes = PdfReportService.generate_report(
            prediction_result=result,
            original_image=pil_image,
            overlay_image=result.get(
                "gradcam_overlay_pil"
            ),
            report_id=report_id
        )

    except Exception as e:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to render PDF report: {str(e)}"
        )

    download_filename = (
        f"neuroscan_report_{report_id}.pdf"
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{download_filename}"'
            ),
            "X-Report-Id": report_id
        }
    )
