# Minimum Viable Agent (MVA) — Bootcamp QA Día 01

Agente que asiste a un ingeniero de QA: analiza un Work Item (WI) a partir de 3 fuentes que se contradicen y genera un plan de pruebas validado con Pydantic. Equipo: Darío Tabares, David Buitrago, Diego Villarraga (responsabilidad colectiva, sin silos).

## Comandos

- `uv sync` — instalar dependencias (Python 3.12, gestionado por uv)
- `uv run pytest -v` — correr la suite (debe pasar al 100%)
- `uv run python src/main_mva.py` — ejecutar el agente
- Tras `uv add <pkg>`, regenerar: `uv export --no-hashes --no-header --no-emit-project --format requirements-txt > requirements.txt`

## Flujo de desarrollo (TDD)

Para todo cambio de código, en este orden:

1. **Tests unitarios primero**: escribir o actualizar los tests en `tests/test_unitarias.py` (LLM simulado, sin API key) que describan el comportamiento esperado.
2. **Luego el código**: implementar en `src/` lo necesario para cumplir esos tests.
3. **Después, ejecutar los tests** (`uv run pytest -v`) para comprobar que pasan; si alguno falla, corregir el código (no debilitar el test) y volver a ejecutar. No dar la tarea por terminada sin la suite en verde.

## Estructura (proyecto uv bare, plano según la guía)

- `src/` sin paquete: los imports son directos (`from schemas import QATestPlanOutput`); pytest tiene `pythonpath = ["src"]`.
- `src/schemas.py` — `TestCaseItem` y `QATestPlanOutput`
- `src/logger.py` — Audit Trail: trace_id, timestamp, reasoning_trace, tools, output
- `src/tools_and_rag.py` — `fetch_tfs_and_git_data(wi_id) -> str` y `search_meet_transcript_rag(wi_id, query) -> str`
- `src/main_mva.py` — CLI y API pública (`generate_test_plan`, `answer_question`, `run_test_plan`, `run_question`)
- `src/agent_loop/` — el agente como bucle de LangGraph: `sense` → `reason` (LLM) → `plan` (LLM) → `act` (un paso del plan por nodo, con checkpoint por paso; `act` ↺ `act`) ↺ `sense` hasta alcanzar el objetivo (máx. `MVA_MAX_ITERATIONS`; reintento desde el paso pendiente tras `MVA_PLAN_RETRY_DELAY`), con FCoT fractal (RECAP → REASON → VERIFY por vuelta y por paso). Más `verify.py` (reglas: grounding y ¿objetivo alcanzado?), `tools.py` (catálogo), `memory.py` (corto plazo en memoria, largo plazo en Chroma), `prompts.py` (IC), `llm.py` y `graph.py`. Los nodos que llaman al LLM deben recibir y pasar `config` para quedar en la misma traza de LangSmith.
- `src/grounding.py`, `src/evaluation.py`, `evals/golden_set.json` — grounding verificable y evaluación (Nivel 4)
- `chroma.db/` — vector store persistente (no se sube); los tests usan una carpeta temporal (`tests/conftest.py`)
- `mocks/wi_<id>_*.json` — datos de prueba. **Nunca quemar datos en el código**: siempre leerlos de `mocks/`.
- `tests/test_mva_day1.py` — solo las 5 pruebas de aceptación, contra el LLM real (`uv run pytest -v -m llm`).
- `tests/test_unitarias.py` — tests unitarios de cada pieza, con LLM simulado y embeddings falsos (sin API key).

## Contratos (no cambiar sin acuerdo del equipo)

- `TestCaseItem`: `test_id: str`, `category: Literal["functional","ui_visual","edge_case","bug_hunt"]`, `given_context`, `when_action`, `then_expected: str`, `grounding_source: Literal["TFS","MEET_PO_DEMO","GIT_DIFF_DISCREPANCY"]`
- `QATestPlanOutput`: `wi_id: str`, `status: Literal["READY_FOR_QA","ESCALATE_TO_HUMAN_MISSING_DATA"]`, `confidence_score: float = Field(ge=0.0, le=1.0)`, `detected_discrepancies: List[str]`, `human_escalation_reason: Optional[str]`, `test_cases: List[TestCaseItem]`
- `fetch_tfs_and_git_data` devuelve `{"error": "Work Item not found"}` si no existe el archivo, nunca un traceback.

## Reglas de negocio

1. Lo que dice la PO en Meet tiene prioridad sobre TFS, pero la contradicción se registra en `detected_discrepancies`.
2. Si el git diff contradice Meet o la regla de negocio → discrepancia + caso `bug_hunt` o `edge_case`.
3. Datos faltantes o corruptos → `confidence_score < 0.85`, `ESCALATE_TO_HUMAN_MISSING_DATA`, sin inventar pruebas.
4. Si algo no está en ninguna fuente, decirlo explícitamente; nunca alucinar.

## Pruebas de aceptación (deben cubrirse en `tests/test_mva_day1.py`)

1. WI-4052 → `READY_FOR_QA`, confianza ≥ 0.85, 3 trampas: recargo 8.5% (Meet) vs 5% (TFS) con `MEET_PO_DEMO`; `days_overdue >= 30` en vez de `> 30` (probar día 30 exacto); `disablePayButton={false}` vs bloqueo de 3 s pedido en Meet.
2. WI-4099 → `ESCALATE_TO_HUMAN_MISSING_DATA`, confianza < 0.85 (audio de Meet corrupto + commit null).
3. "¿Cuántos segundos dura el spinner al pagar con Visa?" (WI-4052) → responder que no existe en las fuentes.
4. WI-9999 → error controlado, sin traceback.
5. Logs muestran Recap → Reason → Verify y `pytest -v` en verde.

## Progreso

Estado por nivel de madurez, decisiones y pendientes: @.claude/progreso.md

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
