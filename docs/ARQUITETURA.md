# OpenStereo 3 — notas de arquitetura e decisões

## 1. O que havia antes

**OpenStereo 0.1 (2009–2011, wxPython)** — ~18 800 linhas, das quais ~9 400 são
componentes wx copiados (`customtreectrl`, `floatspin`, `bitmaps`) e ~2 000 são
diálogos de propriedades escritos à mão. A matemática (`EigenStat`, `ContourDefs`,
`PlotDefs`, `MiscDefs`) estava correta, mas:

* cálculo, desenho e interface misturados (ex.: `CalcContourSchmidt` publica uma
  mensagem pubsub de dentro do cálculo; `PlotContourSchmidt` abre `wx.MessageDialog`);
* funções duplicadas (`CalcEigenPlane`/`CalcEigenLine`, `doPlanarDDD`/`doPlanarRH`/
  `doFault`… quase idênticas);
* listas de 19 valores retornadas como tupla e reempacotadas em dicionários;
* laços Python elemento a elemento (a contagem por cone é O(nós × dados) em Python puro);
* cache de densidade feito comparando listas de parâmetros posição por posição.

**OpenStereo 2 (GitHub, PyQt5)** — avanço grande: projeções com rotação,
talude (envelope de daylight, limites laterais, cones de atrito), diedros retos,
inversão de Michael, importação de shapefile, xlsx e malhas PLY. Problemas
estruturais:

* `DataItem` **herda de `QTreeWidgetItem`**: o dado científico é um widget, então
  nada pode ser calculado ou testado sem Qt;
* `os_base.py` com 2 366 linhas concentra quase toda a lógica;
* depende de `auttitude` (biblioteca pequena, de um único mantenedor) para a
  geometria, e de `ply2atti`, `xlrd`, `PyShp`, `networkx`;
* PyQt5/Qt5 já estão fora de suporte.

## 2. Organização escolhida

Três camadas com dependência em um só sentido:

```
core/      numpy puro — conversões, projeções, estatística, densidade, falhas, talude
   ↑
project.py, plotting/, report.py   — modelo do projeto e desenho matplotlib (sem Qt)
   ↑
gui/       PySide6 — janela, árvore de camadas, painéis, interação
```

* **Núcleo sem interface**: tudo o que é ciência pode ser testado com `pytest` e
  usado em scripts/notebooks. Os 30 testes do núcleo verificam casos analíticos
  (raios das projeções, cluster perfeito, guirlanda perfeita, distribuição uniforme
  = 1 MUD, Kamb = σ, recuperação de k de Fisher, tensor conhecido na inversão de
  Michael, conservação dos vetores de deslizamento na rotação) e a equivalência
  com o `EigenStat.py` de 2010.
* **Datasets imutáveis com cache**: a ideia do programa original (calcular tudo ao
  ler, plotar rápido depois) foi mantida com `cached_property` e caches por
  parâmetro. Como os arrays são somente-leitura, um cache nunca fica desatualizado.
  Subconjuntos são datasets novos que guardam os índices das linhas do pai.
* **Densidade independente da rotação**: a densidade é calculada uma vez numa grade
  de Fibonacci (quase uniforme) no hemisfério; a simetria axial dá o outro
  hemisfério. Ao girar a rede, só se reprojetam os nós — por isso os contornos
  acompanham o arrasto do mouse (50 mil polos: 0,6 s no primeiro cálculo,
  0,03 s nos redesenhos seguintes).
* **Uma via de projeção**: toda curva é gerada em 3-D e projetada por um objeto
  `View` (projeção + hemisfério + matriz de rotação). Igual-área/igual-ângulo,
  inferior/superior e rotação arbitrária usam o mesmo código; as curvas são
  cortadas exatamente na primitiva.
* **Camadas no estilo SIG**: cada dataset tem camadas (polos, grandes círculos,
  contornos, autovetores, média de Fisher, roseta, diagramas de forma, talude,
  diedros…), cada uma com um *dataclass* de estilo. Os campos declaram rótulo e
  tipo de widget, e o painel de propriedades é **gerado automaticamente** — para
  criar uma opção nova basta acrescentar um campo. Isso substitui os ~2 000
  linhas de `PropsDlgs.py`.

## 3. Comunicação entre painéis (pubsub → sinais Qt)

Um único `ProjectController(QObject)` guarda o projeto e emite sinais
(`changed`, `structure_changed`, `selection_changed`, `current_changed`).
Cada painel se conecta ao que precisa. Vantagens sobre pubsub: os sinais são
declarados (dá para ver no código quem emite o quê), são verificados pelo Qt e
os pedidos de redesenho são agrupados por um temporizador de 0 ms (várias
edições no mesmo ciclo de eventos → um redesenho). Painéis ocultos só
redesenham quando aparecem. O núcleo e o `plotting` não conhecem o controlador.

## 4. Matplotlib ainda é a melhor escolha?

Para este programa, sim. As alternativas avaliadas:

| Biblioteca | Ponto forte | Por que não aqui |
|---|---|---|
| **matplotlib** | Exportação vetorial (PDF/SVG/EPS) de qualidade para publicação, `contourf` em malha triangular, maduro | Mais lento que GPU — resolvido com cache e reprojeção |
| pyqtgraph | Muito rápido e interativo em Qt | Exportação vetorial fraca, sem contorno preenchido em malha irregular |
| VisPy | Renderização em GPU | Exagerado para ~10⁴ pontos; exportação para publicação difícil |
| Plotly / Bokeh | Interatividade web | Exigiria um navegador embutido (QtWebEngine, +150 MB) |

A interação (rotação por arrasto, laço, polígono, cone, medida, leitura sob o
cursor) foi feita com os eventos do matplotlib e os seletores `LassoSelector`/
`PolygonSelector`. Rotação por arrasto: ~40 quadros/s no tocher com polos,
grandes círculos, contornos e autovetores, ~29 com 15 mil polos e contornos
(1400×900; modo rápido, ver 7.11). Como o desenho está isolado em `plotting/`,
trocar de biblioteca no futuro só afetaria essa camada.

**Vista 3D**: feita com `mplot3d` do matplotlib, sem dependências novas, com a
mesma exportação vetorial e rotação pelo mouse. Limitação conhecida: o mplot3d
não tem *z-buffer*; a ordem de desenho usada (esfera, densidade, discos, traços,
pontos, vetores) é correta olhando o hemisfério pelo lado aberto e aproximada
nas outras direções, e discos transparentes que se cruzam podem sair na ordem
errada. Se isso incomodar, o módulo `plotting/view3d.py` pode ser trocado por
PyVista/VTK (profundidade e transparência corretas, +100–150 MB no pacote) sem
mexer no resto.

**PySide6 em vez de PyQt**: é a ligação oficial da Qt Company, licença LGPL
(compatível com a GPL do OpenStereo e com qualquer distribuição futura), API
quase igual à do PyQt.

## 5. Distribuição sem dependências

A versão Linux usa o *python-build-standalone* (o mesmo Python usado pelo `uv`)
mais as wheels oficiais, com versões e checksums fixos. O script
`packaging/linux/prune_bundle.py` faz automaticamente a limpeza que em 2010 era
manual: remove testes, exemplos, cabeçalhos, Tk, módulos Qt não usados (Qml,
Quick, Designer, traduções…) e mantém as bibliotecas Qt por **fecho de
dependências** (entradas `NEEDED` dos ELF), então nada que seja realmente
usado é apagado. Resultado: 62 MB compactado, 270 MB descompactado.

Detalhes que costumam quebrar programas Qt 6 no Linux e já estão tratados:

* `libxcb-cursor0` (exigida desde o Qt 6.5 e ausente em muitos desktops) vai junto,
  numa versão compilada contra uma glibc antiga;
* PySide6 fixado em 6.9.3, a última série com wheels `manylinux_2_28` → roda em
  glibc ≥ 2.28 (Ubuntu 20.04+, Debian 10+, RHEL/Rocky 8+). As versões 6.10+
  exigem glibc 2.34.

Windows e macOS: o código é multiplataforma (Qt, matplotlib, `pathlib`) e o
mesmo esquema funciona (o python-build-standalone também existe para essas
plataformas; no macOS é preciso um `.app` e assinatura). Ainda não foi testado
nessas plataformas — o workflow em `.github/workflows/tests.yml` roda os testes
nos três sistemas.

## 6. Notas científicas

Convenções e unidades para o usuário (densidade, códigos de sentido, roseta,
taludes, diferenças em relação ao OS2): `docs/CONVENTIONS.md`.

* **Média de Fisher para dados axiais**: o código de 2010 somava as normais sem
  reorientá-las. Quando os polos cruzam a primitiva, extremidades opostas do
  mesmo eixo se cancelam e o vetor resultante fica subestimado (no
  `tocher.txt`: R = 105 em vez de 136; k e α95 também mudam). Agora os eixos
  são orientados para o hemisfério de V1 antes da soma. Para dados num só
  hemisfério os dois métodos coincidem exatamente (testado).
* **Unidades de densidade**: MUD (múltiplos da distribuição uniforme). Para o
  cone de 1 % da área, MUD = "% por 1 % de área" tradicional. Kamb em σ
  (uniforme = σ, normalmente 3).
* **Máximo de densidade**: contagem por cone e diedros retos produzem platôs;
  o máximo informado é o eixo principal dos nós do platô (e quantos são), não
  um nó arbitrário.
* **Convenção de falhas**: normal para cima apontando para a capa; vetor de
  deslizamento = movimento da capa; tensão positiva (σ1 = autovalor mais
  negativo). Dextral: o bloco oposto move-se para a direita (s·t < 0, t = direção
  pela regra da mão direita). O desvio entre a estria medida e o plano é
  informado por linha; desvios > 10° são destacados no relatório.
* **Michael (1984)** supõe |τ| igual em todas as falhas, portanto tem um pequeno
  viés com dados sintéticos de um único tensor (até ≈3° nos eixos e ≈0,004 em φ no
  teste). O sistema linear em si é exato (verificado com as trações verdadeiras).
* **Talude**: deslizamento planar, em cunha (todas as interseções de pares;
  amostragem aleatória com semente registrada acima de 200 mil pares) e
  tombamento flexural. Tombamento direto ainda não foi implementado.

## 7. Inversão de paleotensão

Módulo `core/paleostress.py`, com os sete métodos do apêndice de Sasvári &
Baharev (2014): Angelier (1990), Mostafa (2005), Michael (1984), Fry (1999),
Shan et al. (2004), Spang (1972) e Turner (1953). Cada inversão é uma camada
do conjunto de falhas; o método e os parâmetros ficam em Properties, e várias
camadas permitem comparar métodos.

**Validação contra o SG2PS** (código LGPL, resultados de referência na pasta
`etalon`): no mesmo conjunto de 38 falhas, Angelier, Mostafa, Michael, Fry e
Shan reproduzem os eixos principais e o R do SG2PS com diferença < 0,01°;
Spang também, com a opção de construção P/T "linear weights (as SG2PS)";
ANG e RUP por falha coincidem (`tests/test_paleostress.py`).

Decisões que diferem do SG2PS ou do texto do artigo:

* **Angelier (1990)**: mesma função objetivo e mesmas restrições, mas em vez
  de resolver a quártica em ψ, a minimização em ψ é feita por varredura densa
  + seção áurea, resolvendo os termos fora da diagonal por mínimos quadrados em
  cada ψ. Dá o mesmo resultado (testado) e é mais simples de verificar.
* **Fry (1999)**: o tensor isotrópico satisfaz todas as equações; em vez de
  "pegar o segundo menor autovalor", a direção isotrópica é removida
  explicitamente, o que continua bem definido quando os dados ajustam um
  tensor exatamente (dois autovalores nulos). Como no SG2PS, o vetor de cada
  falha é normalizado (peso igual por falha).
* **Fry e Shan** não precisam do sentido de movimento para achar os eixos;
  usam todas as falhas e só usam as de sentido conhecido para fixar o sinal.
* **Spang/Turner**: por padrão P e T ficam exatamente a α da direção de
  deslizamento (rotação). O SG2PS pondera s e n linearmente por α/90, o que só
  é exato a 45°; essa construção existe como opção para reproduzir resultados.
  O texto do artigo diz que σ3 do Turner é o autovetor do *menor* autovalor do
  tensor T; o código do SG2PS (e o que faz sentido físico) usa o *maior* — segui
  o código. Os eixos do Turner são ortogonalizados (no SG2PS não).
* **RUP** segue a definição implementada no SG2PS (|τ − λs|²/λ, em %), só para
  Angelier e Mostafa (o artigo diz que não existe para os outros).
* **λ = √3/2** (Angelier), confirmado no código do SG2PS; ajustável.
* Com dados sintéticos exatos, Fry, Shan e Mostafa recuperam o tensor
  exatamente; Michael e Angelier têm um viés pequeno (alguns graus) porque
  supõem cisalhamento de mesma magnitude em todas as falhas.

### 7.1 Diedros retos: três variantes (`core/dihedra.py`)

O método escolhe-se nas propriedades da camada *Right dihedra*. A rede de
contagem mostra a % de falhas cujo diedro compressivo (P) contém cada nó;
σ1 deve estar onde vale 100 % e σ3 onde vale 0 % (o TENSOR/Win-Tensor conta o
diedro extensional, isto é, 100 − P %).

* **Angelier & Mechler (1977)** — só a rede de contagem (comportamento anterior).
* **Delvaux & Sperner (2003), "improved right dihedron" (Win-Tensor)** —
  σ1 = orientação média dos nós a 100 % P, σ3 = média dos nós a 0 % P, depois
  ortogonalizados (mantém-se fixo o eixo de campo menor — o artigo não diz qual);
  R = P%(σ2)/100 (empírico, ±0,1, confiável para 0,25 < R < 0,75); rejeição
  opcional por *Counting Deviation* (CD > média + 1 ou 2 desvios), iterada.
  Diferenças: grade Fibonacci em vez da grade de 384 pontos; sem os pesos 1–9
  por falha; os testes de compatibilidade de fraturas de tração/compressão
  (cone de 16,7°) não foram incluídos.
* **Lisle (1987, 1988) "right trihedra"** — restrição adicional: σ1 e σ3 não
  podem estar no mesmo par de quadrantes limitados pelos planos S–N e O–N
  (q(u) = (u·O)(u·S), O = N×S, com sinais opostos para σ1 e σ3; verificado em
  10 000 falhas sintéticas). Os campos de σ1/σ3 (nós ≥ limiar % e ≤ 100 −
  limiar %) são reduzidos iterativamente. É sensível a ruído: nos dados de
  Angelier (1979), com limiar 100 % o campo de σ3 é eliminado (20 das 38
  falhas violam a regra mesmo com o tensor ótimo, por desvios ANG de 5–30°);
  com 90–97 % dá σ1 subvertical e σ3 ≈ 324/7.

### 7.2 Incerteza por bootstrap e dilation tendency

* **Bootstrap** (`paleostress.bootstrap`): as falhas são reamostradas com
  reposição e a inversão é repetida *n* vezes (padrão 500, semente explícita,
  `numpy.random.default_rng(seed)`). O estereograma mostra as nuvens de σ1, σ2
  e σ3; a aba Paleostress e o relatório dão o ângulo que contém X % das réplicas
  em torno de cada eixo e o intervalo de R. Mede só a incerteza pelo número
  finito de falhas — não o erro do modelo nem erros comuns a todos os dados.
  Roda num processo separado, de baixa prioridade e com uma thread de BLAS (barra de status). Réplicas degeneradas são
  contadas e informadas, nunca descartadas em silêncio. Custo nos dados de
  Angelier (38 falhas), por 1000 réplicas: Michael, Fry, Shan, Spang, Turner
  < 1 s; Angelier ≈ 15 s; Mostafa ≈ 14 min (iterativo).
  Nas réplicas de Michael/Fry/Shan/Mostafa os cones de σ2 e σ3 passam de 50°:
  com R ≈ 0,1 o tensor é quase uniaxial e σ2/σ3 são mal definidos — é
  informação real, não defeito.
* **Dilation tendency** Td = (σ1 − σn)/(σ1 − σ3) (Ferrill et al. 1999), mapa em
  função do polo do plano. Depende só dos eixos e de R, portanto sai direto de
  qualquer inversão com razão de tensões (não de Turner). Os contornos do mapa
  são configuráveis (`tendency_levels` em `PaleostressStyle`): intervalos iguais
  de 0 a 1 (padrão, 10 intervalos), níveis "redondos" entre o mínimo e o máximo
  do mapa, ou lista do usuário (validada em [0, 1]); preenchimento, linhas e
  rótulos das linhas são independentes (`tendency_levels()` em
  `plotting/stereonet.py`). A *slip tendency*
  Ts = τ/σn (Morris et al. 1996) precisaria também de σ3/σ1, que a inversão de
  estrias não dá — ficou de fora.
* O método de inversão de McFarland et al. (2012), por rejeito sem estria, não
  foi implementado: é coberto pela patente US 8.589.080 (SwRI).

### 7.3 Recursos do Win-Tensor

* **Separação de dados**: menu de contexto de um dataset de falhas → *Split by
  counting deviation*. Gera datasets "CD compatible" e "CD incompatible" (e
  "unknown sense", se houver), com as camadas do original copiadas e as linhas
  de origem registradas. Repetir no incompatível separa outra fase.
* **Página de diedros na aba Paleostress**: as camadas de diedros visíveis
  aparecem na lista; histograma do CD (usadas × rejeitadas, média e limiar),
  eixos brutos × ortogonalizados com o valor de contagem (C.V.) em cada eixo,
  R, R′, regime, SHmax/SHmin. O relatório traz também o CD de cada falha.
* **Exibição em pontos graduados** (como o TENSOR): área do ponto ∝ % P, numa
  grade de 400 nós.
* **Símbolo de tensões horizontais** (opcional, estereograma e aba): setas para
  dentro (pretas) quando a tensão horizontal é mais compressiva que a vertical,
  para fora (brancas) quando menos; comprimento ∝ |S − σv|; ponto central
  preto/cinza/branco = σ1/σ2/σ3 vertical. Essa é a definição adotada aqui — o
  símbolo publicado (Delvaux et al. 1997) é descrito só graficamente.
* Não incluídos: pesos 1–9 por falha, fraturas de tração/compressão (cone de
  16,7°) e a coluna "C.A." do Win-Tensor (definição não verificada).

### 7.4 Janelas de conjunto (como as "curved set windows" do Dips)

* Camada `set_window` por janela (modo "Set window" no estereograma: arrastar
  entre cantos opostos; fora do círculo = janela que atravessa a primitiva, com
  plunge negativo; Shift junta a janela ao conjunto selecionado). Cantos, nome e
  cor editáveis nas propriedades. Faixa de trend = arco menor entre os cantos,
  ou o maior com `long_arc` (> 180°; trends iguais = anel inteiro). No arrasto,
  quem decide é o trend varrido (acumulado com sinal): mais de meia volta dá o
  arco maior, uma volta inteira dá o anel. Projetos antigos ficam no arco menor.
  O arrasto continua fora dos eixos (coordenadas pelo pixel do evento), e um
  ponto além da imagem do plunge -89 (na igual área a rede acaba no raio √2)
  volta para ela mantendo o trend.
* Janelas com o mesmo nome formam um conjunto (união, cada ponto conta uma vez).
  Sobreposição entre conjuntos diferentes, opção do dataset: a mais recente
  leva (regra do Dips), a primeira mantém, ou o ponto fica em todos.
  A pertença é recalculada da lista ordenada de janelas — apagar uma janela
  nunca deixa pontos "órfãos" (problema descrito na documentação do Dips).
* Estatísticas por conjunto (Fisher 1953): n, polo/plano médio, K, cone α,
  θ63 = 81°/√K; no estereograma, relatório, exportação (coluna `set`) e
  "Datasets from sets".

### 7.5 Ponderação de Terzaghi

* Travessia por dataset (planos e falhas), nas propriedades do dataset: linear
  (trend/plunge: scanline, furo) ou planar (dip direction/dip da superfície
  mapeada), ângulo mínimo de viés (padrão 15°, como o Dips) e a chave "aplicar".
* Linear: W = 1/sin a, sin a = |n·t| (Terzaghi 1965; documentação do Dips).
  Planar: W = 1/sin δ, sin δ = |n × m| (Palmström 2005, wJd) — a documentação
  do Dips não dá a fórmula planar. W limitado a 1/sin(ângulo mínimo).
* Aplicada a contornos (estereograma, 3D, relatório; normalização por Σw, então
  1 MUD continua = uniforme; Kamb recusado, pois seu σ supõe contagens), rosácea
  e média ponderada dos conjuntos (marcador losango). Exportação ganha a coluna
  `terzaghi_weight`. Posições dos polos e estatísticas de Fisher não mudam.

### 7.6 Conferência com a dissertação do DIPS (Diederichs 1990)

* Terzaghi (p. 107–108): linear w = 1/A, planar w = 1/√(1 − A²), A = |polo·eixo|;
  limites e normalização pelo total ponderado conferem com a implementação.
* Janelas (p. 114–116): faixas de trend e plunge; parte "dobrada" invertida;
  média por soma vetorial, ponderada e não ponderada — confere.
* K de Fisher ponderado (eqs. 3.6–3.7): pesos normalizados para somar N,
  R = |Σ w′v|, K = (N − 1)/(N − R); usado nos conjuntos com Terzaghi ligado.
* Contorno "Fisher, DIPS" (sec. 5.3.5 e apêndice): K = ln 0,05/(cos p − 1) a
  partir do cone de contagem p (área %), distribuição truncada em p, influência
  = probabilidade de cair no círculo de contagem do nó (até 2p), calculada por
  quadratura; a integral iguala o cilindro de Schmidt (testado, erro < 0,1 %).
  Saída em MUD (= % por 1 % de área para cone de 1 %).
* Declinação: "Correct magnetic declination…" cria um dataset novo (true =
  magnético + declinação leste); convenção escolhida explicitamente — a
  dissertação usa oeste positiva. Travessia e janelas de conjunto acompanham.

### 7.7 Mecanismos focais

* `plugins/seismology/focal.py`: leitura de NDK (GCMT, 5 linhas por evento), planos nodais
  (Aki & Richards 1980; vetores em E, N, Up), plano auxiliar, tensor de momento
  (r, t, p) → (E, N, Up), eixos P/B/T, Mw (Kanamori 1977), classificação de
  Álvarez-Gómez (2019, FMC) e diagrama de Kaverina et al. (1996), ângulo de
  Kagan (1991), razão CLVD (Frohlich & Davis 1999).
* `FocalMechanismSet` é um `FaultSet` (plano de falha = plano nodal 1 ou 2,
  trocável no menu do dataset) que guarda os dois planos, os tensores e os
  dados do evento — todas as ferramentas de falhas valem.
* Validação com o catálogo de exemplo (GCMT, maio de 2026, 200 eventos):
  plano auxiliar e eixos P/T calculados a menos de 2° dos do GCMT (planos
  arredondados a graus); autovetores dos tensores a menos de 1°.
* ISC Bulletin (CSV de "focal mechanism solutions"): várias soluções por
  evento (agências). Na importação: uma por evento, com prioridade de autor
  GCMT > NEIC > GFZ > IPGP > ISC-PPSM (mesmo autor repetido: a primeira do
  arquivo), ou todas. Ordem ISC dos componentes: MRR MTT MPP MRT MTP MPR; M0 em
  N·m (convertido a dyne·cm). Plano 2 ou tensor ausentes: plano calculado,
  beach ball pelo duplo-casal. Conferido no exemplo: tensor × planos (Kagan
  < 5°) e eixo T × T do arquivo (< 2°) em todas as 119 soluções.
* Aba "Focal mechanisms": beach balls (tensor completo ou duplo-casal; quadrantes
  de compressão/T pintados), por classe ou cor única, ordenação e páginas;
  diagrama de Kaverina com campos das classes.

### 7.8 Sismologia: segunda etapa

* **Vavryčuk (2014)**: inversão conjunta iterativa (Michael 1984 + escolha do
  plano mais instável, I da eq. 16; tensão escalada σ1 = 1, σ2 = 1 − 2R,
  σ3 = −1); 1.ª iteração com planos sorteados (semente explícita). Atrito fixo
  0,6 por padrão. A busca de μ (0,2–1,2, maior instabilidade média) é opcional:
  em testes sintéticos (falhas a 30° de σ1) ela escolhia μ baixo com escolha de
  planos oscilante e errada; por isso só aceita execuções convergidas e não é o
  padrão. Planos escolhidos podem ser aplicados ao dataset (plano de falha por
  evento). Validação: 93 % dos planos corretos (máximo possível 92,5 % com o
  tensor verdadeiro), σ1 < 5°.
* **Kagan (1991)** em matriz (einsum) e agrupamento hierárquico por ligação
  média com limiar; vista de comparação entre agências (mesmo evento).
* **Hudson et al. (1989)**: (T, k) e (u, v) como no RFOC (Kim & Lees);
  decomposição ISO = k, CLVD = 2|ε|, DC = 1 − 2|ε| da parte desviadora.
* **Regime do World Stress Map** (Zoback 1992): NF/NS/SS/TS/TF/U e SHmax.
* Importação de tabelas strike/dip/rake (opcionalmente magnitude).
* Seleção por clique/laço nos diagramas e beach balls → "Subset".
* Exportação para GMT meca (-Sa e -Sm).
* **Polaridades de primeira chegada**: busca em grade de duplos-casais (como o
  FPFIT); melhor solução = menor número de polaridades erradas e, entre as
  empatadas, a que deixa as estações mais longe dos planos nodais; conjunto
  aceitável (erros ≤ melhor + tolerância) e seu ângulo de Kagan máximo.
* Corrigido: a leitura de tabelas tomava como cabeçalho a primeira linha de
  dados quando a 1.ª coluna era texto (ex.: nome da estação). Agora só é
  cabeçalho se tiver texto numa coluna numérica.

### 7.9 Lineamentos de SIG e criação de datasets

* `core/vector_io.py` lê Shapefile (.shp/.prj; polilinhas 3/13/23) e GeoPackage
  (blobs "GP" + WKB, LineString/MultiLineString, com Z/M) sem GDAL (só struct
  e sqlite3 da biblioteca padrão).
* Azimutes: CRS geográfico → geodésicos (Vincenty 1975) e comprimentos em m;
  CRS projetado → azimute de quadrícula ou verdadeiro somando a convergência
  meridiana (Transverse Mercator/UTM: inversa de Snyder 1987). Conferido contra
  PROJ 9 (pyproj 3.8): inversa < 1e-8°, convergência < 2e-5°, azimute
  verdadeiro de um segmento a 0,001° do geodésico do PROJ.
* Um azimute por linha (corda do 1.º ao último vértice, comprimento ao longo da
  linha) ou por segmento. Sem .prj: só com confirmação, como plano projetado.
* "New dataset (type attitudes)": tabela para digitar medidas de qualquer tipo
  de importação. Modo "Digitize" no estereograma: clique = polo (planos) ou
  linha; botão direito desfaz o último.

### 7.10 Paleomagnetismo e ASM

* `plugins/paleomag/paleomag.py`: direções são **vetores** (D, I > 0 para baixo; x = E,
  y = N, z = up). Fisher (1953), correção de acamamento (rotação em torno da
  direção do acamamento; parcial = fração do mergulho), separação de polaridade
  como o `flip` do PmagPy, VGP com dp/dm (Butler 1992, calculado por vetores,
  sem o teste de ramo da longitude), polo médio com os VGPs reversos invertidos,
  corte de Vandamme (1994, média recalculada a cada passo) e envelope de
  Deenen et al. (2011).
* Testes de campo: dobra por bootstrap (Tauxe & Watson 1994; τ1 calculado com
  as somas dos produtos externos e contagens de reamostragem, vetorizado) e
  McElhinny (1964, com polaridades reunidas); reversão por Watson V_w com a
  classificação de McFadden & McElhinny (1990) e por bootstrap das componentes
  cartesianas (Tauxe 2010). Todos com semente explícita.
* `plugins/paleomag/ams.py`: tensores no formato do PmagPy/MagIC (x11 x22 x33 x12 x23 x13
  em N, E, baixo), convertidos para E, N, up. Pj e T (Jelinek 1981),
  estatística de Hext/Jelinek (σ pela dispersão entre espécimes, nf = 6(N−1)),
  bootstrap simples (Constable & Tauxe 1990) com elipses de Kent.
* `core/distributions.py`: quantis da distribuição F sem SciPy (beta
  incompleta por fração contínua + bissecção; fórmula fechada para d1 = 2).
* `plugins/paleomag/pmag_io.py`: tabelas MagIC 3.0 e 2.5 (sites/samples/specimens; a linha
  de acamamento e a de direção do mesmo site são reunidas). Tensores em
  coordenadas de espécime são recusados (precisam da orientação da amostra).
* No estereograma, direções para cima ficam na mesma declinação com símbolo
  vazado e o α95 tracejado (convenção paleomagnética: espelho no plano
  horizontal, não antípoda). Aba "Paleomagnetism": teste da dobra, teste de
  reversão e diagramas Pj-T/Flinn.
* Conferido contra PmagPy 4.x nos arquivos de exemplo dele: Fisher, dotilt,
  dia_vgp e eixos/elipses de Hext coincidem até o arredondamento (o PmagPy
  calcula autovalores em float32); limites do teste da dobra iguais (83–119 %);
  ângulo crítico de Watson dentro da variação de Monte Carlo. A correção de
  acamamento reproduz as direções corrigidas gravadas no arquivo MagIC do Osler.

### 7.11 Leitura de tabelas e rotação rápida (testes do a36, Arthur Endlein)

Uma campanha externa de testes do a36 (Arthur Endlein, nov. 2026) apontou
problemas na leitura de arquivos e no desempenho da rotação; entrou o
seguinte:

* **Leitura de tabelas** (`core/io.py`): o delimitador é o que divide a
  maioria das linhas em vários campos (antes, todas as linhas precisavam ter
  o mesmo número de vírgulas, e um CSV com uma linha incompleta era lido em
  silêncio como azimutes com vírgula decimal); campos entre aspas pelo módulo
  `csv`; `;` só é comentário quando não é o delimitador; UTF-16 pelo BOM
  ("Texto Unicode" do Excel), depois UTF-8, Windows-1252, Latin-1; erros de
  intervalo com o número da linha do arquivo. A janela de importação permite
  escolher o delimitador, se a primeira linha é cabeçalho e a planilha.
* **Excel** (`core/xlsx.py`): `.xlsx` lido só com a biblioteca padrão
  (zipfile + XML; sem openpyxl), reconhecido pelo conteúdo; adaptado do
  importador de projetos do OS2 do Arthur. `.xls` antigo dá mensagem clara.
* **Notação de quadrante** (`core/notation.py`): `N30E`, `S10W`, `45SE`,
  com as regras do `translate_attitude` do auttitude (o leitor do OS2).
* **Sentido de movimento**: o código inteiro precisa casar (antes só o 1.º
  caractere: "right-lateral" virava inversa); códigos desconhecidos são
  listados com as linhas. R continua = inversa (Angelier/T-TECTO); a janela
  avisa quando L e R aparecem juntos.
* **Estrias fora do plano**: na importação de falhas, as que estão a mais de
  20° (padrão, como o OS2) do plano ficam de fora e são listadas.
* **Sniff de plug-ins protegido**: um plug-in cujo teste de formato dá
  exceção não impede mais a abertura de arquivos.

**Rotação** (menu Exibir → Desenho na rotação; padrão = rápido):

* *Contornos na esfera* (`plotting/spherecontour/`, protótipo do Arthur): os
  ±nós de Fibonacci são triangulados uma vez na esfera, as isolinhas e faixas
  são traçadas uma vez em 3-D (marching triangles) e cada vista só gira,
  recorta no hemisfério e projeta. Interpolação linear nos triângulos 3-D, por
  isso os contornos não "tremem" na rotação; difere do `tricontourf` em
  ~0,2 % dos pixels. Mapas de tendência de dilatação e regiões de diedros
  continuam com triangulação.
* *Blit* (`plotting/blit.py`): no arrasto, os objetos que registraram uma
  função de atualização (`StereonetRenderer.mover`, disponível para
  plug-ins) são animados; os outros que dependem da vista (rótulos, setas,
  mapas) ficam ocultos; o fundo estático é capturado uma vez. Ao soltar, um
  desenho completo normal.
* *Rascunho no arrasto* (`StereonetRenderer.draft`, também para plug-ins):
  mapas que só existem para uma vista (tendência de dilatação/deslizamento,
  campos σ1/σ3 dos diedros de Delvaux e de Lisle) registram uma função que,
  no início do arrasto, cria um substituto com os mesmos valores e níveis
  contornados na esfera (sem rótulos de isolinha); ele gira com a rede e
  some no desenho completo ao soltar. Eixos σ (paleotensão e diedros),
  nuvens do bootstrap, polos da tendência e os pontos graduados dos diedros
  passaram a ser movidos (`mover`).
* Modos: rápido (esfera + blit), esfera com redesenho completo, clássico
  (redesenho completo com `tricontourf`, o comportamento anterior).

### 7.12 Pedidos do relatório do a36

* **Autovetores**: ponto e plano (círculo máximo normal) para cada um de V1,
  V2 e V3 (`EigenStyle.pole_v*`, `plane_v*`); o antigo "girdle" de projetos
  até a38 vira `plane_v3`. O relatório lista os três planos.
* **Suavização automática do núcleo de Fisher** (`core/density.py`,
  `ContourStyle.k_rule`): Diggle & Fisher (1985), k que maximiza a
  verossimilhança por validação cruzada (deixando um de fora), o mesmo
  objetivo do `optimize_k` do auttitude/OS2 (tocher: k = 81,0), exato até
  3000 medidas (matriz n×n); Robin & Jowett (1986), k = 2(1 + n/σ²). O k
  usado aparece na legenda e no relatório.
* **Desfazer/refazer** (`gui/undo.py`): em vez de um comando por ação,
  instantâneos. `Controller.notify` agenda, ao fim da passada do laço de
  eventos, a comparação do projeto com o último instantâneo; se mudou, um
  passo com os dois estados vai para a `QUndoStack`. Os datasets são
  imutáveis, então o instantâneo compartilha os objetos (com seus caches) e
  copia só nomes, visibilidade, camadas, estilos e vista (~0,5 ms). Mudanças
  seguidas da mesma camada ou da vista a menos de 1 s viram um passo só
  (rolar um spin box). A rotação por arrasto é um passo. Abrir ou criar
  projeto limpa o histórico; a seleção não faz parte dele.
* **Projetos do OS2** (`plugins/openstereo2_import/`, de Arthur Endlein):
  lê `.openstereo` empacotados ou com arquivos vinculados como o OS2 lia
  (mesmo dialeto CSV, linhas de cabeçalho, notação, `.xlsx` pelo
  `core/xlsx.py`), mapeia estilos e camadas e lista num relatório o que
  mudou ou ficou de fora. O k automático do OS2 vira `k_rule =
  "diggle_fisher"`. Testes em `tests/test_os2_import.py` com projetos
  gravados pelo próprio OS2 (`tests/data/os2_import/`); as comparações
  diretas com o OS2 e o auttitude ficaram na suíte do autor.
* **Interseção por clique** (modo "Intersect great circles" do
  estereograma): cada clique pega o círculo máximo desenhado mais próximo
  (conjuntos visíveis de planos com "Great circles" ligado ou de falhas com
  "Fault planes"; distância angular |v·n| até 3°, `INTERSECT_PICK_TOLERANCE`);
  o segundo dá a linha (`plane_intersection`), que vai para um conjunto de
  linhas digitalizadas (botão direito remove a última). Planos a menos de
  `INTERSECTION_MIN_ANGLE` (5°, o mesmo de Data → Intersections) são recusados.

### 7.13 Densidade de conjuntos grandes (S13)

* **Só pares próximos** (`core/density.py`, `_kernel_sum_local`): os dados
  (e seus antípodas) e os nós são agrupados pelo centro mais próximo de 600
  células na esfera; para os nós de uma célula só entram os dados das células
  a menos de (ângulo de corte + raios das duas células). Cones, Kamb e DIPS
  são zero além do seu ângulo: resultado idêntico. Fisher e cossenos são
  truncados onde a contribuição desprezada é < 10⁻⁷ MUD (`TRUNCATION`);
  com corte acima de 60° (k pequeno) avaliam-se todos os pares. Potências
  inteiras dos cossenos por quadrados sucessivos. rand_50k, 2000 / 8000 nós:
  Fisher k=100 1,0 → 0,5 s / 3,3 → 1,4 s; cone 1 % 0,6 → 0,2 s / 2,0 → 0,2 s;
  Kamb 0,5 → 0,1 s; DIPS 1,6 → 0,5 s / 7,0 → 1,2 s.
* **Em segundo plano**: no estereograma interativo
  (`StereonetRenderer.defer_density`), densidades com mais de 10⁷ pares
  dado×nó (ou k automático de Diggle & Fisher com mais de 300 medidas) não
  são calculadas no desenho: a legenda diz "computing…", o controlador as
  calcula numa thread (o numpy libera o GIL) junto com a triangulação
  esférica da grade, guarda no cache do dataset e redesenha. Erros vão para o
  cache e aparecem na figura como os outros. Scripts, exportação, 3-D e
  relatório calculam na hora. rand_50k com os contornos padrão: maior pausa
  da interface ~100 ms (antes 1–3 s), quase toda do desenho dos 50 mil polos.

## 8. Plug-ins

O programa-base tem as redes estereográficas, roseta, diagramas de fábrica,
3D, estatística, falhas e paleotensão. Sismologia (mecanismos focais),
paleomagnetismo/ASM e a análise cinemática de taludes são **plug-ins**
(`src/openstereo/plugins/seismology/`, `paleomag/` e `kinematics/`): ciência,
desenho, interface e dados de exemplo ficam dentro de cada um, e o núcleo não
sabe que eles existem. A análise cinemática (deslizamento planar e em cunha,
tombamento flexural e direto, numa camada só, tudo ligado por padrão) mantém
o tipo de camada `slope` e o estilo `SlopeStyle` de antes, então projetos
antigos abrem com ela. O tombamento direto foi o primeiro recurso novo feito
direto como plug-in: critérios de Hudson & Harrison (1997) como no Dips
(zonas 1 e 2 entre os limites laterais, acima de 90° − mergulho do talude,
separadas pelo cone de atrito; zona 3 oblíqua dentro do cone de atrito;
planos de base pelos polos, deslizantes na zona 1). Validado com retas e
planos construídos para cada zona e fronteira (`tests/test_kinematics.py`);
não há resultado de referência externo. Taludes em balanço (mergulho da face
até 179°): `daylights` (v·n > 0) substitui o mergulho aparente; tombamento
só estendido (ver `CONVENTIONS.md`). Guia para quem escreve
plug-ins: `docs/PLUGINS.md`.

* **Registros** (`registry.py`, sem Qt): tipos de dado, tipos de camada (com o
  estilo e as funções de desenho na rede e em 3D), tipos de importação,
  leitores de arquivo, seções do relatório, abas, entradas de menu, ações do
  menu de contexto e pastas de exemplos. O próprio programa registra ali os
  seus tipos (`project.py`, `importers.py`); `LAYER_KINDS`, `STYLE_TYPES`,
  `DEFAULT_LAYERS` e `IMPORT_TYPES` são esses mesmos dicionários.
* **Carregador** (`plugin_loader.py`): procura `<nome>.py` ou `<nome>/__init__.py`
  em `OPENSTEREO_PLUGIN_PATH`, na pasta do usuário e em `openstereo/plugins`;
  o primeiro nome encontrado vale. Cada plug-in vira o módulo
  `openstereo_plugins.<nome>` (importações relativas funcionam numa pasta) e
  recebe um `PluginAPI` em `register(api)`, que anota o dono de cada registro.
  Erro na importação ou no `register` → tudo o que o plug-in registrou é
  removido e o traceback aparece em Ajuda → Plugins; o programa abre normalmente.
  Plug-ins desativados (QSettings `plugins/disabled`) nem são importados.
* **Desenho**: as camadas-base continuam desenhadas pelos renderizadores; para
  as demais, `StereonetRenderer` e `Sphere3DRenderer` chamam `LayerType.draw`
  e `draw3d`, com ajudantes públicos (`label`, `contour`; `points`,
  `directions`, `planes`, `arrows`, `ends`). A ordem de desenho vem de
  `LayerType.zbase`.
* **Projetos sem o plug-in**: datasets e camadas de tipos desconhecidos são
  guardados como lidos (`Project.unavailable`, `DatasetItem.unavailable_layers`),
  o usuário é avisado e eles são gravados de volta sem mudança.
* **Pacotes**: a pasta de plug-ins sai de `site-packages` e fica visível ao lado
  do executável (`plugins/`); os lançadores definem `OPENSTEREO_PLUGIN_PATH`.
* Os dois plug-ins embutidos provam a API: juntos usam todos os tipos de
  registro (menos `api.style`). O exemplo `docs/plugin_example/beta_diagram.py` (diagrama β) é o
  modelo pequeno, carregado pelos testes (`tests/test_plugins.py`), que também
  verificam o isolamento de plug-ins quebrados.

## 9. Próximos passos sugeridos

1. Instaladores Windows (`.exe`/MSIX) e macOS (`.app` assinado) no CI.
2. Tradução pt-BR da interface (Qt Linguist).
3. Importação xlsx, shapefile e malhas PLY (existentes no OpenStereo 2).
4. Bootstrap/intervalos de confiança na inversão de tensões; método de
   Angelier (1990); tombamento direto.
5. Desfazer/refazer (o modelo de dados imutável facilita).
6. Adicionar planos/linhas clicando na rede (existia no OpenStereo 2).
