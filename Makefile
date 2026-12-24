# vector-search-at-scale — operator workflow
#
# `make up SCALE=1m` brings up one VPC + three EC2 backends (pgvector, qdrant, weaviate)
# at the named scale tier. `make down SCALE=1m` tears them all back down. State lives in
# terraform/envs/benchmark/terraform.tfstate (local, single-operator) by default.
#
# Where the tier comes from: `SCALE=<tier>` on the command wins for that command.
# Without it, plan/up/down pass no `-var scale_tier` at all, so Terraform reads
# `scale_tier` from terraform/envs/benchmark/terraform.tfvars, and asks for it if
# that is not set either. SCALE deliberately has no default here: a default would
# be passed as `-var`, which outranks terraform.tfvars, and `make up` would apply
# that tier over the one the operator wrote in the file (#316).

ENV := terraform/envs/benchmark
TF := terraform -chdir=$(ENV)
TIER_VAR := $(if $(strip $(SCALE)),-var "scale_tier=$(strip $(SCALE))")

.PHONY: help fmt fmt-check validate init plan up down output destroy clean

help:
	@echo "vector-search-at-scale infra workflow"
	@echo ""
	@echo "  make fmt              terraform fmt -recursive"
	@echo "  make fmt-check        terraform fmt -check -recursive (CI gate)"
	@echo "  make validate         terraform init -backend=false + validate per module"
	@echo "  make plan SCALE=1m    terraform plan for the given tier (1m | 10m | 100m)"
	@echo "  make up SCALE=1m      apply the plan"
	@echo "  make down SCALE=1m    destroy everything in the env's state"
	@echo "  make destroy          the same as make down"
	@echo ""
	@echo "  Tier for plan/up/down: SCALE=<tier> wins for that command; without SCALE,"
	@echo "  scale_tier from $(ENV)/terraform.tfvars is used."
	@echo ""
	@echo "  make output           show endpoints from current state"
	@echo "  make clean            wipe local terraform state (DOES NOT destroy AWS resources)"

fmt:
	terraform fmt -recursive terraform

fmt-check:
	terraform fmt -check -recursive terraform

# Validate every leaf directory (modules + envs) without contacting AWS.
validate:
	@for dir in terraform/modules/* terraform/envs/* ; do \
	  echo "==> validating $$dir" ; \
	  ( cd $$dir && terraform init -backend=false -input=false >/dev/null && terraform validate ) || exit 1 ; \
	done

init:
	$(TF) init -input=false

plan: init
	$(TF) plan $(TIER_VAR)

up: init
	$(TF) apply -auto-approve $(TIER_VAR)

output:
	$(TF) output

down:
	$(TF) destroy -auto-approve $(TIER_VAR)

# Terraform's own word for `down`. `destroy` sat in .PHONY with no rule, and
# make treats a phony target without one as having nothing to do: `make destroy`
# printed "Nothing to be done" and exited 0 with the instances still running (#324).
destroy: down

# Doesn't touch AWS — only useful after a successful `make down`.
clean:
	rm -rf $(ENV)/.terraform $(ENV)/.terraform.lock.hcl $(ENV)/terraform.tfstate*
