Universidade Federal de São Carlos
<br>Ciência da Computação
<br>Pesquisa Acadêmica

Grupo L:
- Felipe Ottoni Pereira
- Letícia Almeida P. de A. Ferreira
- Lívia Thomaz Noritake

<br>
Sorocaba,  2026
<br><br>

# Classificação de defeitos em chapas de aço

Neste trabalho, investigamos como a padronização dos atributos afeta o KNN na classificação de defeitos em chapas de aço. Comparamos a escala original com a padronização Z-score na base Steel Plates Faults. Nos dois casos, usamos os mesmos 27 atributos e um KNN com cinco vizinhos, distância euclidiana e pesos uniformes.

## Como executar

O [notebook principal](grupo_l_efeito_padronizacao_knn_steel_plates.ipynb) reúne a exploração dos dados, a comparação dos modelos, os gráficos e a conferência dos resultados.

O ambiente validado usa **Python 3.10**. Na raiz do projeto, crie um ambiente virtual e instale as dependências. No PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name pesquisa-academica --display-name "Pesquisa Academica (Python 3.10)"
```

Abra o notebook no VS Code, com a extensão Jupyter, ou em uma instalação do Jupyter. Selecione o kernel **Pesquisa Academica (Python 3.10)** e execute todas as células em ordem. O arquivo de dependências inclui o kernel; a interface do VS Code ou do Jupyter deve estar instalada separadamente.

A instalação dos pacotes precisa de internet. Depois disso, o notebook usa os dados locais e pode ser executado sem conexão. Ele localiza a raiz do projeto mesmo quando aberto em uma subpasta e atualiza as tabelas em `resultados/`, os gráficos em `figuras/` e os registros do ambiente. Não é preciso executar scripts auxiliares.

## Dependências

O [requirements.txt](requirements.txt) continua necessário para preparar o ambiente. As versões estão fixadas para reproduzir o ambiente em que o notebook foi validado; não representam necessariamente os lançamentos mais recentes. O arquivo inclui as bibliotecas de análise, o IPython usado para exibir tabelas e imagens e as ferramentas de execução e registro do ambiente.

Use um ambiente virtual para evitar conflitos com bibliotecas de outros projetos. Atualizar os pacotes ou a versão do Python exige executar novamente o notebook e conferir as métricas e as predições.

## Organização

- `grupo_l_efeito_padronizacao_knn_steel_plates.ipynb`: implementação completa e resultados executados.
- `requirements.txt`: versões dos pacotes usados no ambiente validado.
- `dados/`: CSV original, metadados da UCI e dicionário de variáveis.
- `resultados/`: partições, predições, métricas, estatística e relatório `RESULTADOS.md`.
- `resultados/exploracao/`: tabelas e registro de ambiente da análise exploratória.
- `figuras/`: todos os gráficos da exploração e da comparação dos modelos.

## O que comparamos e o que encontramos

Separamos 1.552 registros para o desenvolvimento e 389 para o teste, mantendo a proporção das classes e a semente 42. No desenvolvimento, usamos validação cruzada com cinco partes e cinco repetições. Os dois modelos recebem as mesmas divisões, e o padronizador aprende somente com o treino de cada avaliação. Mantemos os hiperparâmetros fixos, sem balanceamento, seleção de atributos ou remoção de registros.

Usamos o F1 macro como métrica principal para dar o mesmo peso a cada classe na média.

| Avaliação | F1 macro sem padronização | F1 macro com padronização |
| --- | ---: | ---: |
| Validação cruzada (média) | 0,332385 | 0,745464 |
| Teste | 0,308973 | 0,741573 |

A padronização melhorou o desempenho neste experimento. O resultado é coerente com o uso de distâncias pelo KNN: na escala original, atributos com valores maiores podem dominar a escolha dos vizinhos. O notebook também apresenta os resultados por classe para mostrar onde o modelo melhorou e onde ainda encontra dificuldade.

Como as divisões de treino se sobrepõem, os 25 escores de validação não são independentes. A comparação estatística usa o teste t corrigido aproximado de Nadeau e Bengio como análise exploratória. O teste final já foi consultado; repetir a execução reproduz essa avaliação, sem fornecer uma nova avaliação externa. Os resultados também não demonstram, por si só, redução do efeito do desbalanceamento ou desempenho semelhante em outras fábricas.

Ao final, uma conferência independente recalcula os 50 escores de validação a partir das predições e verifica as 389 predições de teste de cada modelo por cálculo de distâncias e votação.

## Fonte dos dados e elaboração

Fonte: Buscema, Terzi e Tastle (2010), [Steel Plates Faults, UCI 198](https://doi.org/10.24432/C5J88N), licença CC BY 4.0.

A implementação e os materiais de apoio foram elaborados com assistência de IA. Cabe aos integrantes revisar o conteúdo, compreender as escolhas do experimento e observar as regras de autoria da disciplina.
