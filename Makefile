.PHONY: test lint run check install

# Image de démonstration par défaut
DEMO_IMAGE ?= ./data/Tour_Eiffel_Wikimedia_Commons.jpg

install:
	pip install -r requirements-dev.txt

test:
	pytest tests/ -v

lint:
	ruff check pySaliencyMap/ scripts/ tests/ makeSMaps.py
	mypy pySaliencyMap/ --ignore-missing-imports

run:
	python makeSMaps.py $(DEMO_IMAGE)

check: lint test
	@echo "Toutes les vérifications passent."
