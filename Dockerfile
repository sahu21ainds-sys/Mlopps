# use python:3.10-slim as base image
FROM python:3.10-slim

# set working directory
WORKDIR /app

# copy requirements.txt
COPY requirements.txt .
COPY app/ ./app/
COPY diabetes.csv .
COPY train.py .

# install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Train the model
RUN python train.py

# expose port
EXPOSE 8000

# run the application
CMD ["python", "app/app.py"]