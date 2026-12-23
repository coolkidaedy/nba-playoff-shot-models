PYTHON ?= python3
RUN = $(PYTHON) -m scripts

.PHONY: all prepare validate evaluate figures test pivot

all:
	$(MAKE) prepare
	$(MAKE) validate
	$(MAKE) evaluate
	$(MAKE) figures
	$(MAKE) pivot

prepare:
	$(RUN).audit_playoffs $(FLAGS)
	$(RUN).prepare_features $(FLAGS)
	$(RUN).prepare_model_inputs

validate:
	$(RUN).shot_selection
	$(RUN).playoff_weights
	$(RUN).audit_recency
	$(RUN).nested_selection
	$(RUN).check_nested

evaluate:
	$(RUN).freeze_shot_selection
	$(RUN).evaluate
	$(RUN).training_errors

figures:
	$(RUN).unsupervised
	$(RUN).robustness

test:
	$(PYTHON) -m unittest discover -s tests

pivot:
	$(RUN).forecast_pivot
	$(RUN).plot_forecast_pivot
