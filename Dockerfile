FROM python:3.9.12

WORKDIR /root/docker_temp
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

CMD ["python"]