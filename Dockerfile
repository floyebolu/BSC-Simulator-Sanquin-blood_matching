FROM python:3.9.12

WORKDIR /root/docker_temp
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN mkdir -p /home/folarin/data/S099_blood_orders \
    && ln -s /home/folarin/data/S099_blood_orders data

CMD ["python"]