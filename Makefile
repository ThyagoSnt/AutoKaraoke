.PHONY: help build run gpu-setup all

help:
	@echo "Available targets:"
	@echo "  build      Build Docker images using docker compose"
	@echo "  run        Run the ml-gpu container and remove it after exit"
	@echo "  gpu-setup  Install and configure NVIDIA Container Toolkit for Docker"
	@echo "  all        Run gpu-setup, build, and run in sequence"

build:
	docker compose build

up:
	docker compose up

gpu-setup:
	sudo apt-get update
	sudo apt-get install -y nvidia-container-toolkit
	sudo nvidia-ctk runtime configure --runtime=docker
	sudo systemctl restart docker

all: gpu-setup build run
