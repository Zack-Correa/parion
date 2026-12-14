# Primeira inferência com o motor pré-treinado

Instale o wheel local no ambiente da aplicação. O núcleo usa a biblioteca padrão do Python 3.11–3.14. O exemplo de transporte usa o cliente OpenAI opcional do host.

```sh
python -m pip install './dist/parion-0.2.0rc4-py3-none-any.whl[openai]'
```

### Declare a referência e o catálogo uma vez

Neste exemplo, a aplicação atende a tickets de manutenção de um turno em Python, JavaScript, SQLite ou XPath. Ela já usava High e disponibiliza os outros dois esforços do mesmo modelo. Os preços abaixo são ilustrativos, em microdólares por milhão de tokens. Substitua-os pelas tarifas e pelos limites do seu contrato.

```python
from parion import (
    InferenceConfig, InferenceOptimizer, ModelProfile, Request, SessionBudgetLedger,
    UtilityPreferences, serve_maintenance_response,
)

model = "gpt-5.6-luna"

def available(effort):
    return ModelProfile(
        effort, model, max_input_tokens=32768, max_output_tokens=1600,
        input_price=1_000_000, cache_read_price=100_000, output_price=3_000_000,
        execution=InferenceConfig("openai", model, "reasoning.effort", effort,
                                  generation_parameters={"max_output_tokens": 1600}),
    )

app = InferenceOptimizer(
    reference=available("high"), candidates=[available("medium"), available("low")],
    workload_kind="software_maintenance", workload_scope="my-single-turn-tickets-v1",
    rubric="functional-maintenance-v1",
    pretrained=UtilityPreferences(preference="balanced", cache_write_price=1_000_000),
)
ledger = SessionBudgetLedger("inference-budget.sqlite")
ledger.create_session("maintenance", limit_microusd=500_000)
```

Fornecer `UtilityPreferences` autoriza o uso de evidência transferida pelo nome solicitado do modelo e pelo workload declarado. Omita o argumento para usar a política conservadora. A aplicação pode declarar `maintenance_repair` ou `regression_fixture` se o fluxo inteiro tiver aquele contrato. No fluxo misto, o SDK reconhece as instruções estruturadas de ticket e fixture. Quando a aplicação conhece a linguagem pelo arquivo ou formulário, pode passar `maintenance_language` automaticamente. Para instruções de reparo com linguagem de saída explícita, o SDK também consegue identificá-la localmente.

### Execute a chamada

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(max_retries=0)  # usa as credenciais já configuradas pelo host

async def infer(prompt, input_upper_bound, attempt_id, charge):
    request = Request(prompt, input_tokens=input_upper_bound, max_output_tokens=1600)
    decision, receipt = await serve_maintenance_response(
        app, request, create=client.responses.create, charge=charge, ledger=ledger,
        session_id="maintenance", attempt_id=attempt_id, max_cost_microusd=20_000,
    )
    return receipt.value.output_text, decision.profile.execution.effort_value
```

Passe a função síncrona do host `charge(response, profile)`. Ela devolve o custo total daquela resposta em microdólares inteiros ou `None` se o faturamento estiver incompleto. Para a tarifa do exemplo, a conta em microdólares é o arredondamento para cima de tokens de entrada ordinários + 0,1 × leituras de cache + gravações de cache + 3 × tokens de saída. Separe as parcelas da entrada e conte o raciocínio uma única vez na saída. O host deve fornecer um teto de entrada incluindo framing, respeitar o envelope e conciliar reservas pendentes. Se as gravações custarem mais que a entrada ordinária, configure também `max_input_price` para cobrir essa tarifa. Use um ID estável por tentativa autorizada.

Com o recurso distribuído e a tarifa acima, esta chamada escolhe Medium e transmite esse esforço ao executor. O texto devolvido é a resposta do executor. Os ganhos por chamada variam.

```python
prompt = ("Maintenance ticket: preserve zero counts\nCurrent implementation:\n"
          "function count(x) { return x || 1 }\nReturn the corrected JavaScript function.")
# No contexto assíncrono da aplicação:
# text, effort = await infer(prompt, 512, ticket_attempt_id, charge_from_my_billing)
```

### Escolha a preferência

| Preferência | Valor atribuído a um segundo poupado |
| --- | ---: |
| `savings` | US$ 0 |
| `balanced` | US$ 0,0002 |
| `speed` | US$ 0,001 |

O modo equilibrado permite pagar até US$ 0,001 adicional **em expectativa** por chamada. O orçamento da sessão e o teto da requisição usam a exposição máxima. Configure `max_extra_microusd=0` para vetar prêmios esperados. O valor marginal de tempo também pode ser substituído com `time_value_microusd_per_second`.

O padrão admite limites estimados de 2 pontos percentuais de perda líquida de aceitação e 6 de perdas individuais frente a High. Há uma margem de incerteza no cálculo. A qualificação independente continua disponível pelo fluxo conservador de calibração e validação. O estudo de manutenção cobre uma tentativa por chamada. Falhas chegam ao consumidor e cobram os recursos consumidos. Reexecução automática está desativada neste adaptador.
