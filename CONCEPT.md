# Balshoy Mesh Concept

**Status:** Experimental proof of concept. Interfaces, component boundaries, and
the list of implemented features may change without notice. This document
records the current concept; it is not a production specification.

## 1. Idea

Balshoy Mesh applies the idea of a mixture of experts at the level of an
event-driven system. Instead of one large model that must handle every task, a
request is decomposed into a DAG of typed subtasks. Each subtask is routed to a
small, specialized model or tool that performs one narrow function well.

A "model" in Balshoy Mesh is not necessarily a transformer or even a neural
network. An agent can be a small language model, a classifier, a deterministic
Python function, an external HTTP service, or an arbitrary runtime behind the
same contract. The core does not depend on a specific inference framework:
vLLM, `transformers`, ONNX, llama.cpp, or any other backend are implementation
details of an agent.

The name describes the routing analogy, not a literal implementation of
mixture-of-experts layers inside one model. Decomposition and routing happen
across independent agents, with an explicit dependency graph between steps.

## 2. Why This Exists

The system targets **small specialized models on modest hardware**: CPU
machines, small shared GPUs, and edge devices.

- One large model needs one large, expensive GPU and still underperforms on
  tasks outside its specialization.
- Many small models can each do one thing reliably, for example
  `code_review`, `doc_gen`, `translate`, or data extraction.
- A request is decomposed into typed steps so each step goes to the narrow
  model or tool that handles it.
- The planner, also a small model, handles the one job that needs a wide view:
  scheduling the steps.

The win is **decomposition over hardware**, not raw throughput or scale-up. It
is about cost, memory, and the ability to keep serving on equipment that is
already available.

The approach has two known costs that must be measured rather than assumed:

- **Error cascade.** Each step feeds the next. Small models hallucinate more
  often, and errors propagate through the graph.
- **Latency and total tokens.** N small calls are slower and more expensive in
  total than one call to a larger model. The trade-off is justified by hardware
  flexibility and specialization, not by speed.

## 3. Goals and Non-Goals

### Goals

- Decompose a user request into a validated DAG of typed tasks.
- Route each task to the most suitable registered agent.
- Keep agents model-agnostic and independently replaceable.
- Maintain our own capability registry with agent metadata, versions, schemas,
  and runtime descriptions.
- Store model weights and other binary artifacts in an S3-compatible artifact
  store; keep only references and checksums in the registry.
- Expose a single OpenAI-compatible HTTP API to clients.
- Validate the concept end to end with deterministic stubs before training or
  deploying real models.

### Non-Goals

- Replacing general agent frameworks such as LangChain or LangGraph. Balshoy
  Mesh focuses on routing to specialized models and tools.
- Training or fine-tuning models as a core feature. Fine-tuning may be used to
  improve the planner, but is not the purpose of the framework.
- Storing dialogue indefinitely. Only active context with a TTL is intended.
- Being a RAG encyclopedia. Vector memory is for dialogue context, not a
  knowledge base.
- Providing a chat UI. The framework exposes an API; clients render the chat.
- Optimizing for throughput or production scale in the PoC.
- Using an asynchronous message bus in the first PoC. NATS JetStream and
  distributed queues are planned for later phases.

## 4. Core Design Decisions

- **Planner:** the baseline is `Flan-T5-small`. It is small enough for modest
  hardware, but its instruction following and JSON reliability are limited.
  Planner quality is therefore the main PoC risk and is measured separately.
  If plan quality is insufficient, the next options are LoRA fine-tuning for
  the `Plan` schema or replacing it with a small instruct model such as
  `Qwen2.5-0.5B/1.5B-Instruct`.
- **Agent transport:** agents are called through gRPC `AgentService`. An
  in-process adapter implements the same contract for tests and local runs.
  An asynchronous event bus is a separate, later transport layer.
- **Metadata and artifacts:** the Capability Registry is our own metadata
  layer. Model weights, packages, and images live in an S3-compatible Artifact
  Store. The registry stores `uri`, `sha256`, and metadata, not binary files.
- **Runtime backends:** an agent can use any runtime. vLLM is an optional
  backend for some LLM agents, not a common layer for all models.
- **Repository layout:** one git repository with multiple packages in a uv
  workspace. Packages expose explicit public APIs and communicate through
  `mesh-contracts`; a package can later be split into its own repository with
  minimal code changes.
- **Ingress:** the HTTP gateway is a FastAPI application exposing an
  OpenAI-compatible `POST /v1/chat/completions` endpoint.
- **PoC first:** validate contracts, registry metadata, routing, gRPC
  transport, DAG execution, finalization, and the gateway with deterministic
  stubs before introducing real models, NATS, or vector memory.

## 5. Core Contracts

The core operates on its own internal types. The OpenAI format exists only at
the ingress and egress boundary.

### 5.1 Agent and metadata

An agent is an adapter with a `run` operation and metadata described by
`AgentSpec`. The model type is irrelevant: a transformer, local process, HTTP
service, Python function, or rule-based tool all satisfy the same contract.

```python
class ArtifactRef(BaseModel):
    name: str
    uri: str                     # s3://bucket/key or local path in tests
    sha256: str
    size_bytes: int | None = None


class RuntimeSpec(BaseModel):
    kind: Literal["inprocess", "grpc", "http", "subprocess"]
    endpoint: str | None = None    # gRPC/HTTP endpoint for remote runtimes
    entrypoint: str | None = None  # module or command for local runtimes


class AgentSpec(BaseModel):
    id: str                      # concrete executor/model id
    version: str
    capabilities: list[str]      # task types this agent can handle
    description: str             # short catalog description for the planner
    input_schema: dict           # JSON schema of the agent input
    output_schema: dict          # JSON schema of the agent result
    runtime: RuntimeSpec
    artifacts: list[ArtifactRef] = []


class Agent(Protocol):
    spec: AgentSpec

    def run(self, payload: dict) -> dict: ...
```

The PoC implements `inprocess` and `grpc` runtimes. Other runtime kinds are
reserved for later extensions.

### 5.2 Plan and step

```python
class Step(BaseModel):
    id: str                      # unique node id within the plan
    task_type: str               # semantic capability from the registry
    instruction: str             # what to do on this step
    depends_on: list[str] = []   # data dependencies only, by step id


class Plan(BaseModel):
    steps: list[Step]
```

`task_type` is a semantic task type, not a model name. The router selects the
concrete agent from `AgentSpec.capabilities`. A plan may contain several steps
with the same `task_type`; they are distinguished by `id`.

### 5.3 Step result

```python
class StepResult(BaseModel):
    status: Literal["ok", "error"]
    output: dict | None = None
    result_ref: ArtifactRef | None = None
    error: str | None = None
```

For a successful step, `output` must match the agent's `output_schema`. Large
outputs may be stored in the Artifact Store and referenced through
`result_ref` instead of being embedded in the message. A dependent step
receives a mapping `step_id -> StepResult` for all its `depends_on` entries,
not a single parent result. This supports fan-in and branching without losing
data.

## 6. gRPC AgentService Contract

The orchestrator calls agents through `AgentService`. The in-process adapter
implements the same interface without a network call. The base RPCs are
`GetSpec`, `Health`, and `Run`.

`Run` receives a workflow ID, step ID, task type, instruction, and the results
of all dependencies. It returns a `StepResult`. Calls have deadlines and
payload limits. Errors are returned as explicit gRPC statuses and mapped into
`StepResult`; they are never silently converted into model text. Large outputs
use `result_ref`.

```proto
syntax = "proto3";

service AgentService {
  rpc GetSpec(Empty) returns (AgentSpec);
  rpc Health(Empty) returns (HealthStatus);
  rpc Run(RunRequest) returns (RunResponse);
}

message RunRequest {
  string workflow_id = 1;
  string step_id = 2;
  string task_type = 3;
  string instruction = 4;
  map<string, StepResult> dependencies = 5;
}
```

## 7. Components

| Component | Responsibility | PoC implementation |
| :--- | :--- | :--- |
| **Ingress Gateway** | Accept requests and return OpenAI-compatible responses. | FastAPI |
| **Orchestrator** | Run the pipeline `Planner -> Router -> Executor -> Finalizer`. | Python + gRPC client |
| **Planner** | Build a task DAG from the request and the capability catalog. | Flan-T5-small baseline / Qwen2.5-Instruct fallback / fake |
| **Capability Registry** | Own the source of truth for agents, versions, schemas, capabilities, and runtimes. | JSON/SQLite in the PoC; service later |
| **Artifact Store** | Store weights, packages, and images. | S3-compatible storage; local directory in tests |
| **Router** | Resolve a `task_type` to a concrete agent. | Python |
| **Executor** | Validate the DAG and execute steps in topological order. | Python + gRPC or in-process adapter |
| **Finalizer** | Assemble step results into one answer (N -> 1). | Agent with `finalize` capability or deterministic merge |
| **Agent Pool** | Adapters for LLM agents, tools, and external services. | transformers/ONNX/llama.cpp; vLLM optional; arbitrary runtimes |

The model runtime is a replaceable backend behind the `Agent` contract. vLLM is
not the common layer because it applies only to a subset of LLM models.

## 8. Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant Gateway
    participant Orchestrator
    participant Registry
    participant Planner
    participant Router
    participant Executor
    participant Agent
    participant Finalizer

    Client->>Gateway: OpenAI-compatible request
    Gateway->>Orchestrator: prompt
    Orchestrator->>Registry: capability catalog summary
    Orchestrator->>Planner: prompt + catalog
    Planner-->>Orchestrator: Plan (DAG)
    Orchestrator->>Orchestrator: validate plan against registry
    loop ready steps in topological order
        Orchestrator->>Router: task_type + instruction
        Router->>Registry: resolve concrete agent
        Router-->>Orchestrator: agent_id
        Orchestrator->>Executor: run step with all dependency results
        Executor->>Agent: Run(instruction + dependency outputs)
        Agent-->>Executor: StepResult
        Executor-->>Orchestrator: StepResult
    end
    Orchestrator->>Finalizer: plan + results
    Finalizer-->>Orchestrator: final answer
    Orchestrator->>Gateway: OpenAI-compatible response
    Gateway-->>Client: response
```

## 9. Planning, Registry, and Routing

### 9.1 Planner

The baseline planner is `Flan-T5-small`, a small seq2seq model that can run on
modest hardware. Its limitations are the main PoC risk, so plan quality is
evaluated separately.

- Output is constrained to the `Plan` schema: steps with `id`, `task_type`,
  `instruction`, and `depends_on`.
- The planner receives a compact list of allowed `task_type` values from the
  registry. The list is not hardcoded in the prompt.
- Before execution, the plan is validated: unique step IDs, existing
  dependencies, acyclicity, known task types, and a maximum step count.
- Malformed output and validation failures trigger a retry with feedback.
  After the retry budget is exhausted, the result is a `PlanError`.
- Constrained decoding or grammar guarantees syntax, not semantics. Semantic
  usefulness is measured by an evaluation set.

### 9.2 Capability Registry

The Capability Registry is our own metadata layer. Existing registries such as
MLflow or Hugging Face Hub do not describe heterogeneous capabilities and
runtimes in the form this system needs, so metadata is owned here.

A registry record contains an `AgentSpec`: version, capabilities, input and
output JSON schemas, runtime description, and artifact references. The planner
sees short capability descriptions of about 20 to 30 tokens per entry; full
schemas are loaded after an agent is selected.

The PoC API includes `register`, `get`, `list`, `health`, and `resolve`.
Metadata is stored in JSON or SQLite for the PoC and can move to a separate
service later.

### 9.3 Artifact Store

Model weights, packages, and container images are stored in an S3-compatible
Artifact Store. The registry keeps `uri`, `sha256`, and metadata, not the
files themselves. Tests may use a local directory behind the same interface.
The artifact interface provides `put`, `get`, and `exists`, with checksum
verification.

### 9.4 Router

- Input: `task_type`, instruction, and optionally confidence.
- Output: a concrete `agent_id` from the registry.
- If multiple agents support a `task_type`, the PoC uses a simple policy such
  as a configured default agent. More complex selection is a later extension.
- Unknown task types are rejected during plan validation. If a default agent is
  configured for fallback, it is used explicitly; otherwise routing fails with
  a clear error. External cloud models are not used by default.
- Embedding classifiers and automatic catalog updates are optional extensions,
  not PoC blockers.

## 10. Execution and Finalization

### 10.1 Executor

- Validates the plan and computes a topological order.
- Executes ready steps. Sequential execution is sufficient for the PoC;
  parallelism is a later optimization.
- Passes `instruction` and the results of all dependencies by step ID.
- Returns a `StepResult` with explicit status and error. A failed step is not
  disguised as generated text.
- PoC error policy: dependent steps are not executed, and the error is
  propagated into the final result. Retries, DLQ, and fallback agents belong
  to later phases.

### 10.2 Finalizer

- Receives the plan and all step results.
- Assembles N results into one answer, either through an agent with the
  `finalize` capability or through a deterministic merge in topological order.
- Must preserve all substantive results and must not invent facts that are
  absent from the parts.
- Merge semantics are part of the contract, not an implementation detail.

### 10.3 Ingress Gateway

- Accepts a `POST /v1/chat/completions`-compatible request and returns an
  OpenAI-format response, including `usage` as a sum over steps.
- The model name exposed to clients is `agentic-mesh`.
- Direct proxy for simple requests, without decomposition, is an accepted
  future feature. Its implementation is deferred; simplicity criteria and the
  default model will be configurable.
- Streaming and exposure of sub-models remain open questions.

## 11. Invariants and Error Handling

- Step IDs are unique within a plan.
- Every `depends_on` entry references an existing step.
- The dependency graph is acyclic.
- Every `task_type` exists in the Capability Registry.
- A step runs only after all its dependencies have completed.
- Agent inputs and outputs match the agent's JSON schemas.
- Failure at any level (plan, routing, execution, schema, timeout) is returned
  explicitly and never silently replaced with a substitute result.
- A failed dependency prevents dependent steps from running.
- Large payloads are passed by reference, not copied through every hop.

## 12. Stub-First Validation

The PoC begins with deterministic stubs. This validates the contracts,
metadata layer, transport, and orchestration without GPUs, model downloads, or
external services. Real models are then connected through the same interfaces.

Stubs verify:

- Contract schemas, agent manifests, plan validation, and serialization.
- Capability Registry operations, versioning, catalog projection, and
  Artifact Store checksums.
- gRPC `AgentService` calls, deadlines, health checks, and error mapping.
- DAG execution, topological ordering, fan-in, duplicate task types, unknown
  task types, cycles, dangling dependencies, and failed steps.
- Finalization, OpenAI-compatible gateway behavior, and deterministic CI
  acceptance runs without network access.

Stubs cannot verify:

- Planner quality and the validity/usefulness of plans generated by real
  small models.
- Quality of real model outputs and the real error cascade.
- Quality of an LLM-based finalizer.
- Whether decomposition outperforms or matches a direct baseline model on the
  same hardware and requests.

The PoC acceptance criteria include a deterministic network-free run of the
full contour: request, plan, registry resolution, routing, gRPC agent calls,
execution, finalization, and an OpenAI-compatible response. The plan must be
validated against the catalog, include at least one non-transformer agent, and
handle fan-in and step failures explicitly.

## 13. Gate to Real Models

After the stub PoC passes, real components replace stubs one at a time through
the same contracts:

- `Flan-T5-small` as the planner, evaluated on 20 to 50 requests for valid plan
  rate, unknown task types, redundant steps, and meaningful dependencies.
- If quality is insufficient, LoRA fine-tuning for `Plan` or replacement with
  `Qwen2.5-0.5B/1.5B-Instruct`.
- One real specialized agent and one non-transformer agent (tool or HTTP
  service).
- Finalizer evaluation and comparison with a direct model on the same
  requests.
- A go/no-go decision on moving to an event-driven transport (NATS) and later
  phases.

## 14. Target Evolution After the PoC

The following ideas describe the intended direction, not requirements of the
initial PoC.

### 14.1 Transport and Distribution

- **NATS JetStream** as the event bus: orchestrator and agents become separate
  processes; agents consume tasks through queues and consumer groups. gRPC
  remains the synchronous runtime call, while NATS handles asynchronous task
  delivery.
- Subject hierarchy such as `tasks.{type}.{priority}` and
  `results.{workflow_id}.{step_id}`, with separate subjects for DLQ and control
  messages.
- Priorities: `high` routes to fast models, `low` to background batches.
- Large artifacts are not embedded in messages. The bus carries `result_ref`;
  content is stored through a `StoreService` using NATS Object Store for
  transient data and S3/MinIO for persistent or large artifacts.
- Models and tools keep the same `AgentSpec`/`Agent` contract; only the call
  transport changes.

### 14.2 Reliability and State

- **DLQ and retries:** messages that fail after all attempts go to a DLQ; the
  orchestrator either routes them to a fallback agent or returns an error.
- **Idempotency:** a `workflow_id + step_id` key in NATS KV with atomic checks;
  redelivery returns the stored result instead of rerunning the model.
- **Checkpointing:** step statuses are stored in NATS KV with TTL; after a
  restart, the orchestrator restores active workflows.
- **Circuit breaker:** repeated agent failures temporarily remove the agent
  from routing with exponential backoff.
- **Limits:** maximum DAG size, depth, token budget, and cost per request.

### 14.3 Memory, Observability, and API

- **Vector Memory (Qdrant):** dialogue context with TTL and request isolation,
  attached to the planner and agents when needed.
- **Observability:** one `workflow_id` for tracing through all steps, plus
  metrics for task types, latency, and queue depth.
- **Security:** authentication and ACLs on the bus, TLS, tenant isolation, and
  access control for artifacts and memory.
- **SLA and cancellation:** per-step and workflow timeouts, request
  cancellation, and backpressure.

## 15. Open Questions

- **Streaming:** an OpenAI-style SSE stream, or only a final response after the
  DAG is assembled?
- **Model transparency:** does the client see only `agentic-mesh`, or can it
  choose sub-models?
- **Dynamic discovery:** static registry, or automatic agent registration on
  the bus?
- **Direct proxy:** what is the threshold for a "simple" request, and which
  model handles it by default?

## 16. Planned Repository Layout

The implementation is organized as one git repository with independent uv
workspace packages. Each package has a public API, and cross-package imports go
through `mesh-contracts`:

- `packages/mesh-contracts` — Pydantic contracts and generated gRPC stubs.
- `packages/mesh-registry` — agent metadata, versions, manifest validation,
  capability catalog, and registration APIs; depends only on `mesh-contracts`.
- `packages/mesh-artifacts` — `ArtifactStore` for local and S3-compatible
  storage; the registry stores only references and checksums.
- `packages/mesh-core` — Planner, Router, Executor, Finalizer, Orchestrator.
- `packages/mesh-agents` — fake agents and gRPC servers.
- `packages/mesh-gateway` — FastAPI HTTP/OpenAI-compatible facade.

`src/` currently contains an early exploratory prototype. It is not the source
of truth for the contracts and will be reorganized into the package layout as
the PoC progresses.
