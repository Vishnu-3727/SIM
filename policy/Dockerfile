FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1 opencv-python-headless==5.1.0.95 \
 && python -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY robofinals/__init__.py /app/robofinals/__init__.py
COPY robofinals/distributed/ /app/robofinals/distributed/
COPY bc_model.py policy_bc.py model.pt /app/
ENV PYTHONPATH=/app ECM27_MODEL=/app/model.pt
ENTRYPOINT ["python", "-u", "/app/policy_bc.py"]
