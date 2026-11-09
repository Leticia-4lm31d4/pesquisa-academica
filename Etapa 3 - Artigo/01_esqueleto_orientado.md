# Esqueleto orientado — consulta durante a redação no Google Docs

Este arquivo contém perguntas e campos, não prosa para o artigo. As respostas e a redação inicial devem ser produzidas pelos integrantes diretamente no Docs.

Contexto de partida: proposta da [etapa 1](../Etapa%201%20-%20Steel%20Plates%20Faults/02_ficha_e_proposta.md), ainda dependente da confirmação da devolutiva do professor. Tema proposto: efeito da padronização no F1 macro de KNN com cinco vizinhos, na base Steel Plates Faults. Nenhum resultado experimental é pressuposto neste roteiro.

## Título

- Qual contribuição os resultados permitem comunicar, além de nomear o tema?
- O título identifica o fator estudado, a tarefa e o recorte sem prometer superioridade ainda não demonstrada?
- Campo de trabalho no Docs: [título elaborado pelo grupo; revisar após os resultados].

## Autoria

- [Nomes, instituição e demais informações solicitadas pelo professor].

## Resumo — redigir por último

- Qual problema foi investigado?
- Qual método foi efetivamente aplicado, em uma frase?
- Qual é o resultado principal, com valor e contexto de avaliação?
- Que conclusão limitada esse resultado sustenta?
- Conferir: sem citações e sem abertura genérica como “este trabalho apresenta um estudo sobre”. Não preencher com resultados esperados.

## 1. Introdução

- Qual é o contexto da classificação de defeitos e quais fontes sustentam sua relevância?
- Qual problema específico motiva a comparação das escalas dos preditores?
- Qual pergunta será respondida pelo experimento aprovado?
- Qual objetivo verificável e qual hipótese o grupo definiu?
- Qual fundamentação sustenta a hipótese, sem apresentá-la como resultado?
- Qual é a justificativa do recorte? Quais são seus limites?
- Como o restante do texto está organizado?

## 2. Trabalhos relacionados

- Quais conceitos organizam a revisão: escala e distância, classificação de defeitos, avaliação em classes desbalanceadas?
- Quais trabalhos o grupo leu e verificou? Que método, dados e avaliação cada um empregou?
- Qual é o trabalho mais próximo e em que a comparação proposta coincide ou difere dele?
- Que evidências justificam as escolhas do experimento?
- Organizar a discussão por conceito, comparando os estudos; evitar uma lista de resumos por autor.

Ficha de leitura para cada fonte, mantida pelo grupo:

| Referência e DOI/link verificado | Conceito | Dados e método | Achado e local no original | Relação com a pesquisa | Limitação |
| --- | --- | --- | --- | --- | --- |
| [preencher após leitura] | | | | | |

## 3. Método

### 3.1 Conjunto de dados

- Qual versão da Steel Plates Faults foi usada? Qual origem, DOI, licença, citação e data de acesso?
- Quais quantidades de registros, atributos e classes o notebook autoral confirma?
- Como o alvo foi representado? Como impedir que colunas de alvo sejam preditores?
- Quais características de qualidade e distribuição foram verificadas pelo grupo?
- O que a fonte informa sobre a coleta e o que permanece desconhecido?

### 3.2 Variáveis e condições experimentais

- Qual é a variável independente e quais condições serão comparadas?
- Qual é a variável dependente principal?
- Quais parâmetros e procedimentos permanecem iguais?
- Como cada transformação é definida e a quais preditores se aplica?

### 3.3 Protocolo de avaliação e reprodução

- Qual divisão de desenvolvimento e teste foi realmente adotada e por quê?
- Quais estratificação, repetições, sementes e partições foram usadas?
- As duas condições usam exatamente as mesmas partições?
- Como o ajuste de transformações fica restrito ao treino de cada partição?
- Como o teste final fica separado das decisões de desenvolvimento?
- Quais versões das bibliotecas, ambiente e passos permitem reproduzir o notebook?

A proposta anterior mencionava teste de 20%, semente 42 e validação estratificada de cinco partes com cinco repetições no desenvolvimento. São decisões propostas, não exigências do PDF nem procedimentos já executados. Descrever somente o protocolo efetivamente adotado e aprovado.

### 3.4 Métricas e comparação estatística

- Como o F1 macro é calculado, incluindo média entre classes e tratamento de divisão por zero?
- Qual unidade de observação entra em cada resumo? Qual convenção de variância foi utilizada?
- Quais métricas auxiliares ajudam a responder a pergunta sem substituir a principal?
- Como se calculam as diferenças entre condições nas mesmas partições?
- Qual comparação estatística foi escolhida, com quais hipóteses, pressupostos e nível de significância?
- Como o procedimento considera a dependência dos escores de validação cruzada repetida? Validar a escolha com o professor; não tratar os 25 escores propostos como observações independentes.

## 4. Resultados e análise

### 4.1 Comparação principal

- Quais médias, variâncias e diferenças o experimento produziu?
- Qual evidência estatística foi obtida e quais limites ela tem?
- Qual é a magnitude prática da diferença? Como ela responde à pergunta?
- Separar a avaliação de desenvolvimento da avaliação no teste final; não misturar suas amostras nos resumos.

Tabela de planejamento — preencher somente com resultados do notebook autoral:

| Condição | F1 macro médio no desenvolvimento | Variância | Número de avaliações |
| --- | --- | --- | --- |
| Sem padronização | [pendente] | [pendente] | [pendente] |
| Com padronização | [pendente] | [pendente] | [pendente] |

### 4.2 Comportamento por classe e discussão

- Que resultados por classe e confusões ajudam a compreender o resultado principal?
- A evidência sustenta, contraria ou é insuficiente para a hipótese?
- Como os achados se relacionam com os trabalhos efetivamente lidos?
- Quais resultados desfavoráveis também precisam ser relatados?
- Quais limitações decorrem dos dados, da validação e do recorte experimental?
- Não afirmar generalização para outras fábricas, bases ou modelos sem avaliação correspondente.

Toda figura e tabela precisa de legenda, identificação da avaliação e comentário no texto. Inserir apenas as que ajudam a responder à pergunta e coincidem com o notebook.

## 5. Conclusões

- Qual resposta os resultados permitem dar à pergunta?
- Que comentário cabe a cada objetivo definido na introdução?
- Qual contribuição didática e experimental foi demonstrada?
- Quais limitações restringem as conclusões?
- Que futuras perguntas de pesquisa decorrem dessas limitações, além de melhorias técnicas?
- Conferir cada conclusão contra uma medição ou fonte já apresentada; não introduzir resultados novos.

## Referências

- [Lista produzida e conferida pelos integrantes, em padrão ABNT consistente].
- Incluir a referência do conjunto conforme a UCI, com DOI e licença informada no método.
- Garantir correspondência entre citações no texto e lista final, verificando DOI/link e conteúdo de cada fonte.

## Planejamento de espaço — sugestão, não regra de formatação

Para um alvo de 7 páginas: título, autoria e resumo, 0,5; introdução, 1; trabalhos relacionados, 1; método, 1,5; resultados e análise, 1,5; conclusões, 0,5; referências, 1. Ajustar após definir o formato e inserir as figuras, mantendo o total exigido de 6 a 8 páginas.
