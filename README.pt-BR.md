# Radar de Preços de Combustíveis · PySpark + Databricks

[English](README.md) | **Português**

> Estudo independente sobre dados públicos da ANP, sem relação com nenhuma distribuidora.
> Bandeira conforme declarada à ANP; as marcas pertencem aos seus titulares.

Pipeline de dados e modelo preditivo sobre a **pesquisa semanal de preços da ANP**: 3 milhões de coletas posto a posto, de janeiro de 2023 a junho de 2026, com a bandeira de cada revenda.

## Perguntas de negócio

1. **O preço do município vai subir na semana que vem?** Um classificador que antecipa altas de pelo menos 0,5% na mediana municipal.
2. **O preço do petróleo ajuda a antecipar essa alta?** O Brent em reais entra como sinal, e o modelo é medido com e sem ele.
3. **Quanto do barril chega à bomba, e o que acontece se ele subir ou cair?** Repasse medido semana a semana e cenários condicionais para gasolina e diesel.
4. **A inflação de alimentos depois da pandemia acompanha a COVID e as guerras?** Estudo de eventos com dólar, barril, diesel e alimentos.

## Principais recursos

- **Arquitetura medallion no Unity Catalog:** Bronze (texto bruto) → Silver (tipado, deduplicado, com tabela de quarentena) → Gold (tabelas semanais de mercado, bandeira e nacional, e features do modelo), com liquid clustering do Delta nas tabelas grandes.
- **Um pacote, dois ambientes:** o mesmo código de `src/anp_precos` roda localmente (em memória ou Parquet) e no Databricks (Delta). Só a classe `Lago` sabe onde gravar.
- **Validação no tempo:** treino, validação e teste separados por semana, com 1 semana de embargo em cada fronteira; nada é embaralhado.
- **Incerteza honesta:** bootstrap por município para o prêmio de bandeira, bootstrap por semana para o ganho de AUC e bootstrap em blocos para os intervalos do repasse.
- **CI no GitHub Actions:** `ruff check` e a suíte completa de `pytest` em Linux (Java 17, Python 3.12).

## Tecnologias

PySpark 4 · Delta Lake · Unity Catalog · Databricks serverless · MLflow · scikit-learn (HistGradientBoosting, regressão logística) · SciPy · pandas · NumPy · Matplotlib · pytest · ruff · GitHub Actions

## Resultados

Todos os números abaixo vêm das saídas versionadas em [`reports/`](reports/) (`qualidade.json`, `premio_ipiranga_por_produto.csv`, `metricas_modelo.json`, `repasse_e_eventos.json`, `cenarios_bomba.csv`, `eventos.csv`).

### Qualidade dos dados

| Etapa | Linhas |
|---|---:|
| Bronze (como veio da ANP) | 3.038.685 |
| Quarentena (linhas `;;;;` vazias no arquivo do semestre 2025-01) | 9.114 |
| Duplicatas removidas (mesmo posto, produto e dia) | 20 |
| **Silver (válidas)** | **3.029.551** |

Três armadilhas da fonte que o pipeline trata e os testes cobrem: a ANP trocou nomes de bandeira no meio da série (`VIBRA ENERGIA` → `VIBRA`, `ALESAT` → `ALE`), o semestre 2025-02 grava a unidade do GNV como `R$ / m3` em vez de `R$ / m³`, e há campos entre aspas com `;` e quebra de linha.

### Prêmio da Ipiranga sobre os concorrentes do mesmo município

| Produto | Municípios | Prêmio no município típico | IC 95% (bootstrap por município) | Acima / igual / abaixo |
|---|---:|---:|---|---|
| Diesel S10 | 405 | +1,0% | +0,7% a +1,6% | 61% / 10% / 29% |
| Diesel | 362 | +1,1% | +0,8% a +1,5% | 61% / 7% / 32% |
| Gasolina aditivada | 392 | +1,0% | +0,8% a +1,4% | 64% / 8% / 27% |
| Etanol | 388 | +0,9% | +0,4% a +1,6% | 61% / 16% / 23% |
| Gasolina comum | 408 | +0,3% | +0,2% a +0,6% | 60% / 18% / 22% |
| GNV | 55 | 0,0% | 0,0% a 0,0% | 38% / 31% / 32% |

O prêmio é pequeno na gasolina comum, o produto mais comparado pelo consumidor, e maior no diesel e na aditivada. Varia muito por estado (em SP passa de 2,5% na gasolina; ES e AC ficam abaixo do mercado): ver `reports/figuras/premio_uf_*.png`.

![Prêmio por UF](reports/figuras/premio_uf_gasolina.png)

### Modelo: o preço sobe ≥ 0,5% na semana seguinte?

Teste: as últimas 26 semanas (dezembro de 2025 a junho de 2026), nunca usadas para escolha alguma. Taxa de alta no teste: 24%.

| Modelo | ROC AUC | Average precision | Precisão nos 10% mais prováveis |
|---|---:|---:|---:|
| Gradient boosting com o barril em reais | **0,724** | **0,494** | **62%** |
| Gradient boosting sem o barril | 0,690 | 0,382 | 49% |
| Regressão logística sem o barril | 0,683 | 0,437 | 53% |
| Regressão logística com o barril | 0,652 | 0,387 | 46% |
| Persistência (variação da última semana) | 0,518 | 0,300 | 42% |

O "barril em reais" são três features: a variação do Brent × dólar em 1, 4 e 8 semanas, medida até a semana anterior (a EIA divulga o Brent spot com cerca de uma semana de atraso). Os dois modelos foram treinados de novo sem elas, com a mesma partição, a mesma semente e os mesmos hiperparâmetros.

- **O barril ajuda o boosting.** O AUC sobe de 0,739 para 0,752 na validação e de 0,690 para 0,724 no teste. Reamostrando semanas inteiras, o ganho é de +0,013 na validação (intervalo de 90%: +0,004 a +0,024) e de +0,034 no teste (+0,004 a +0,068). Uma nova execução no Databricks repetiu o ganho da validação, mas o intervalo do teste encostou no zero; por isso a decisão de manter a feature se apoia na validação.
- **O ganho do teste depende de um episódio.** O teste contém a guerra do Irã de 2026, quando o Brent foi de cerca de US$ 70 a mais de US$ 120 entre fevereiro e março de 2026. Em boa parte do teste, a variação de 8 semanas do barril está fora de tudo o que o treino viu, então o ganho da validação, num período calmo, é a estimativa conservadora.
- **A logística piora com o barril** (0,683 para 0,652 no teste, e também na validação). O efeito não é linear, e por isso a referência linear da tabela é a logística sem o barril.
- **O barril diz quando, não onde.** Ele é igual para todos os municípios da semana. AUC no teste por produto, com e sem o barril: gasolina aditivada 0,698 / 0,640; gasolina comum 0,698 / 0,654; diesel S10 0,733 / 0,697; etanol 0,715 / 0,692; diesel 0,759 / 0,738; GNV 0,678 / 0,677.
- **O repasse leva semanas.** A variação nacional da última semana é o que mais pesa (importância por permutação); depois vêm a variação local, a dispersão de preços no município e o barril em 4 e 8 semanas. A variação do barril em 1 semana quase não pesa, e a semana do ano continua atrapalhando: 2,5 anos de treino não bastam para aprender sazonalidade.

![Importância por permutação](reports/figuras/importancia_features.png)

### O barril chega à bomba?

Preço médio semanal de revenda no Brasil (ANP) contra o barril de Brent em reais por litro, de 2017 a novembro de 2026.

![Barril e bomba](reports/figuras/barril_e_bomba.png)

Repasse acumulado para cada 1% de alta do barril em reais (entre parênteses, o intervalo de 90% por bootstrap em blocos):

| Produto | Período | 4 semanas | 8 semanas | 16 semanas |
|---|---|---:|---:|---:|
| Gasolina comum | até mai/2023 (paridade de importação) | 0,17% | 0,23% | 0,30% (0,20 a 0,44) |
| Gasolina comum | de mai/2023 em diante | 0,09% | 0,07% | 0,06% (−0,13 a 0,18) |
| Diesel S10 | até mai/2023 (paridade de importação) | 0,16% | 0,22% | 0,33% (0,21 a 0,48) |
| Diesel S10 | de mai/2023 em diante | 0,25% | 0,29% | 0,35% (−0,02 a 0,62) |

- Até maio de 2023, gasolina e diesel repassavam cerca de 30% de uma alta do barril em quatro meses.
- Depois que a Petrobras deixou a paridade de importação, o repasse da gasolina caiu para 6% e não se distingue de zero. O do diesel continuou perto de 35% e ficou mais rápido, mas com intervalo largo (183 semanas e poucos choques grandes).
- A estimativa é uma regressão por MQO das variações semanais da bomba nas variações do barril da mesma semana e das 16 anteriores. Ela não separa mudanças de imposto nem decisões de preço.

![Repasse do barril](reports/figuras/repasse_do_barril.png)

### Cenários: e se o barril subir ou cair?

Ponto de partida: semana de 09/11/2026, com o Brent a US$ 92,8, o dólar a R$ 5,59, a gasolina a R$ 6,48 e o diesel S10 a R$ 7,29 por litro. Preço na bomba 16 semanas depois do salto do barril (intervalo de 90%):

| Cenário | Barril em reais | Gasolina, repasse de hoje | Diesel S10, repasse de hoje | Gasolina, se a paridade voltasse |
|---|---:|---|---|---|
| Barril e dólar ficam onde estão | 0% | R$ 6,41 (6,33 a 6,47) | R$ 7,05 (6,82 a 7,20) | R$ 6,25 (6,13 a 6,32) |
| Escalada: Brent volta ao pico de 12 meses (US$ 127) | +37% | R$ 6,53 (6,17 a 6,76) | R$ 7,88 (7,01 a 8,55) | R$ 6,87 (6,64 a 7,14) |
| Escalada com dólar no máximo da série (R$ 6,19) | +52% | R$ 6,57 (6,09 a 6,89) | R$ 8,17 (6,99 a 9,10) | R$ 7,09 (6,79 a 7,47) |
| Alívio: Brent volta ao piso de 12 meses (US$ 61) | −34% | R$ 6,25 (5,88 a 6,80) | R$ 6,09 (5,36 a 7,18) | R$ 5,51 (5,12 a 5,75) |

- **O risco está no diesel.** Numa nova escalada, ele sobe cerca de 8% (R$ 0,59 por litro) e a gasolina, menos de 1%.
- **A política de preços pesa tanto quanto o barril.** A mesma escalada dá +0,8% na gasolina com o repasse de hoje e +6% se a paridade de importação voltasse.
- **São contas condicionais, não previsões.** As hipóteses saem da própria série, o barril salta de uma vez e fica lá, o repasse é o mesmo para alta e para queda, e imposto, tendência do preço e mudança de política ficam de fora.

![Cenários](reports/figuras/cenarios_bomba.png)

### COVID, guerras e alimentos

O que mudou nos seis meses seguintes ao mês anterior a cada choque:

| Evento | Dólar | Barril em reais | Diesel S10 | Alimentos no mundo (R$) | Alimentos no Brasil | Inflação geral |
|---|---:|---:|---:|---:|---:|---:|
| COVID (mar/2020) | +26% | +1% | −10% | +23% | +4,4% | +0,2% |
| Ucrânia (fev/2022) | −3% | +26% | +36% | −1% | +8,6% | +4,2% |
| Gaza (out/2023) | +1% | −8% | −4% | +4% | +5,0% | +2,5% |
| Irã, 12 dias (jun/2025) | −6% | −7% | −1% | −9% | −1,2% | +1,1% |
| Irã, Ormuz (mar/2026) | −1% | +27% | +13% | +2% | +3,0% | +2,1% |

- **COVID:** em 12 meses os alimentos subiram 15,0% no Brasil, contra 5,2% da inflação geral. O diesel estava caindo: a alta veio com o dólar e com os alimentos no mundo medidos em reais (+48% em 12 meses), não pelo combustível.
- **Correlação existe, mas é modesta.** A inflação de alimentos de um mês acompanha a variação do diesel de um e dois meses antes (0,24 e 0,23) e a dos alimentos no mundo (0,27 e 0,32 em dólares). Uma regressão em dois canais (alimentos no mundo em reais e diesel) explica 23% da variação mensal (15% ajustado) e cerca de um terço da aceleração da inflação de alimentos entre o período anterior à COVID (0,23% ao mês) e março de 2020 a dezembro de 2022 (0,93% ao mês).
- **É descritivo.** Um evento é uma data, e os choques se sobrepõem; a tabela mostra o que aconteceu depois de cada um, não prova a causa. A ANP não pesquisou preços em setembro de 2020, então o diesel daquele mês é interpolado.

![Eventos e alimentos](reports/figuras/eventos_e_alimentos.png)

## Arquitetura

```text
ANP (zip) ─► Volume UC /Volumes/workspace/anp/bruto (descompactado no próprio volume)
   bronze_precos           texto como veio + arquivo de origem
   silver_precos           tipado, 1 linha por posto/produto/dia  ─┐ liquid clustering
   silver_quarentena       linhas rejeitadas + motivo              │ (produto, semana)
   gold_mercado_semanal    UF × município × produto × semana      ─┘
   gold_bandeira_semanal   mediana nacional por bandeira
   gold_nacional_semanal   mediana nacional e variações
   gold_features           features + alvo  ◄── gold_brent_semanal
   └─► scikit-learn + SciPy + MLflow (modelo, métricas, gráficos)

Brent (EIA) e dólar (Banco Central) ─► referencias/*.csv ─► Volume UC
   bronze_brent, bronze_dolar ─► silver_referencias_diarias ─► gold_brent_semanal

Bomba semanal (ANP), IPCA (IBGE), alimentos no mundo (FMI) ─► referencias/*.csv ─► Volume UC
   silver_bomba_brasil ─► gold_repasse_semanal (repasse e cenários)
                       ─► gold_macro_mensal    (estudo de eventos)
```

## Decisões de projeto

- **Leitura defensiva:** BOM, `;` como separador, vírgula decimal, campos entre aspas com quebra de linha e cabeçalho conferido em cada arquivo (`enforceSchema=false`).
- **ANSI ligado:** todo parse usa `try_cast`/`try_to_timestamp`, e a linha ruim vai para a quarentena com o motivo, em vez de derrubar o job ou virar nulo silencioso.
- **Mediana exata:** `percentile_approx(x, 0.5)` devolve a mediana inferior, o que enviesaria o prêmio nos grupos pequenos de município × semana; por isso o pipeline usa `median`, exata.
- **Semana faltante não é semana anterior:** a ANP não visita todo município toda semana; as variações só são calculadas quando a semana anterior existe de fato.
- **Prêmio justo:** a Ipiranga só é comparada com concorrentes do mesmo município e semana, e só quando há pelo menos 2 concorrentes. `RAIZEN MIME` conta como Raízen.
- **Barril sem olhar o futuro:** a semana *t* recebe a variação do barril medida até *t−1*, que é o que o pipeline conseguiria produzir na hora de prever *t+1*.
- **Série de referência ruim derruba a carga:** linha malformada, NaN, valor fora da faixa ou arquivo vazio param o pipeline, e se o barril faltar em mais de 10% das semanas do `gold_features`, a etapa Gold falha em vez de gravar a feature nula.
- **Revisões adversariais antes de publicar:** os problemas encontrados (mediana inferior, nomes antigos de bandeira, o GNV `m3`, early stopping com amostra aleatória, uma semana futura na feature do barril, NaN passando pela validação, testes fracos) foram corrigidos e ganharam teste.

## Como começar

### Databricks (Free Edition)

1. **Workspace → Create → Git folder** com a URL deste repositório.
2. Rode `notebooks/00_preparar_unity_catalog` (cria o schema `anp` e o volume `bruto`). Suba os zips da ANP (`ca-AAAA-SS.zip`, da [página de dados abertos da ANP](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis)) em *Catalog → workspace → anp → Volumes → bruto* e rode a última célula do notebook para descompactá-los. O Brent e o dólar não precisam de upload: os notebooks copiam `referencias/*.csv` do repositório.
3. Rode `01_bronze_silver_gold` e depois `02_analise_e_modelo` (registra no experimento MLflow `/Users/<você>/anp-alta-de-preco`).
4. Rode `03_repasse_e_cenarios`. Ele só usa `referencias/` e só depende do notebook 00.

Catálogo e schema são widgets dos notebooks (`catalogo`, `esquema`; padrão `workspace` e `anp`). Não são necessárias credenciais nem variáveis de ambiente.

### Local

Requer Python 3.11 ou mais recente e Java 17.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
python scripts/rodar_local.py --origem data/raw/csv   # CSVs da ANP descompactados nessa pasta
python scripts/rodar_local.py --etapas repasse        # só repasse, cenários e eventos
python scripts/baixar_referencias.py                  # opcional: atualiza as séries em referencias/
```

No Windows o script usa por padrão `--modo memoria` (checkpoint em memória), porque o Spark só grava em disco no Windows com o `winutils.exe` do Hadoop. Em Linux e macOS o padrão é `--modo parquet`. A execução local completa sobre os 3 milhões de linhas leva cerca de 5 minutos (tempos por etapa em `reports/metricas_modelo.json`).

## Fontes de dados

- [ANP, série histórica de preços de combustíveis](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis) (dados abertos). Esses arquivos **não** estão no repositório (`data/` está no `.gitignore`).
- Brent spot (Europe Brent FOB, US$/barril): U.S. Energy Information Administration, pela [série DCOILBRENTEU do FRED](https://fred.stlouisfed.org/series/DCOILBRENTEU).
- Dólar PTAX de venda: Banco Central do Brasil, [série 1 do SGS](https://www3.bcb.gov.br/sgspub/).
- Preço médio semanal de revenda no Brasil: ANP, [série histórica do levantamento de preços](https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/precos-revenda-e-de-distribuicao-combustiveis/serie-historica-do-levantamento-de-precos).
- IPCA geral e de alimentação e bebidas: IBGE, pelas séries 433 e 1635 do SGS do Banco Central.
- Índice mundial de preços de alimentos: FMI, pela [série PFOODINDEXM do FRED](https://fred.stlouisfed.org/series/PFOODINDEXM).
- Datas dos eventos de 2026: [Banco Mundial](https://blogs.worldbank.org/en/opendata/strait-of-hormuz-disruption-sends-oil-prices-surging), [CNBC](https://www.cnbc.com/2026/04/21/oil-price-iran-war-middle-east.html) e [Diário de Pernambuco](https://www.diariodepernambuco.com.br/economia/2026/03/11709805-petrobras-reajusta-preco-do-diesel-nas-refinarias-em-116-para-rs-365-por-litro.html).

Todos os dados são públicos e reais; o reúso segue os termos de cada fonte. As séries de referência (cerca de 350 KB) ficam versionadas em `referencias/`, para o pipeline rodar igual na máquina local, no CI e no Databricks. Cinco vêm como saíram das fontes; a série semanal da ANP é convertida de `.xlsx` para CSV por `scripts/baixar_referencias.py` (o Spark não lê `.xlsx`), que confere o conteúdo antes de gravar.

## Limitações e próximos passos

- O ganho do barril no teste depende em grande parte de um episódio extremo (a guerra do Irã de 2026); o ganho da validação é a estimativa mais confiável.
- Os horizontes de 1, 4 e 8 semanas do barril foram fixados antes de olhar qualquer métrica do modelo, mas depois de uma análise exploratória do repasse que usou a série inteira, inclusive o período de teste.
- A ordem das linhas que sai do Spark muda o boosting na terceira casa (cerca de 0,001 de AUC entre execuções idênticas).
- Repasse e cenários não separam mudanças de imposto (os cortes de 2022, a volta dos tributos em 2023) nem decisões de preço, e o estudo de eventos é descritivo.
- Próximo passo: a branch aberta `fracao-explicada-alimentos` acrescenta incerteza e análise de sensibilidade à fração da aceleração dos alimentos explicada pelos dois canais.

## Licença

[MIT](LICENSE)
