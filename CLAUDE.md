# OpenStereo 3 — instruções para o Claude

Refatoração do OpenStereo (2010, wxPython) para Python moderno: PySide6 +
matplotlib, interface tipo SIG, pacotes Linux e Windows que rodam sem
instalar nada.
Responder ao usuário em português; código, comentários e interface em inglês.

## Organização local

```
OpenStereo/
├── openstereo/      ← este repositório (git local, ainda sem remoto)
├── releases/        ← pacotes testados pelo usuário: Linux .tar.xz, Windows .zip (fora do git)
├── historico-zips/  ← zip do código de cada versão (openstereo-<versão>-src.zip)
└── etc/             ← backups antigos: NUNCA ler, alterar, mover ou apagar
```

O repositório foi criado a partir dos zips das versões anteriores; as tags
existem para v3.0.0a1 e de v3.0.0a13 em diante (a2–a12 não foram marcadas,
e está tudo bem assim).

## Versões

* A versão fica em dois lugares, sempre iguais: `src/openstereo/__init__.py`
  e `pyproject.toml` (formato 3.0.0aNN).
* O código no repositório já está na versão do **próximo** pacote. Fluxo de
  entrega:
  1. rodar a suíte inteira de testes;
  2. gerar os dois pacotes (`packaging/linux/build_bundle.sh` e
     `packaging/windows/build_bundle.sh`), que usam a versão atual;
  3. commit e tag `v3.0.0aNN` (a tag é obrigatória: o zip do código sai dela);
  4. guardar os arquivos da versão (interrompe se faltar a tag; não sobrescreve nada):
     ```bash
     V=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/openstereo/__init__.py); Z=../historico-zips/openstereo-$V-src.zip; git rev-parse -q --verify "refs/tags/v$V" >/dev/null || { echo "falta a tag v$V"; false; } && { [ -s "$Z" ] || git archive --format=zip --prefix=openstereo/ -o "$Z" "v$V"; } && mv -n dist/OpenStereo-$V-linux-x86_64.tar.xz dist/OpenStereo-$V-windows-x86_64.zip ../releases/
     ```
     (código da tag em `../historico-zips/openstereo-<versão>-src.zip`, pacotes em `../releases/`);
  5. subir a versão para aNN+1 nos dois arquivos e fazer commit.
  Não incrementar de novo antes do próximo pacote.
* Commits pequenos e descritivos. Ainda não há remoto; quando houver, push
  só quando o usuário pedir.

## Comandos

```bash
python -m pytest                        # testes (a GUI roda offscreen sozinha)
python -m pytest tests/test_gui.py      # só a interface
bash packaging/linux/build_bundle.sh    # gera dist/OpenStereo-<versão>-linux-x86_64.tar.xz
bash packaging/windows/build_bundle.sh  # gera dist/OpenStereo-<versão>-windows-x86_64.zip
```

## Pacote Windows

Pasta portátil (sem instalador) com `OpenStereo.exe`, compilada no Linux
(build cruzado, sem Windows nem Wine):

* Python 3.12 do python-build-standalone para Windows + wheels `win_amd64`
  baixadas com `pip --platform win_amd64`, nas mesmas versões de
  `packaging/requirements-bundle.txt`;
* `prune_bundle.py` poda o que não é usado (Qt por fecho de dependências) e
  **falha** se alguma DLL importada não estiver na pasta nem for do Windows
  (lista `SYSTEM_DLLS`); copia o runtime MSVC para junto do `python.exe`;
* `.pyc` gerados com um Python 3.12 Linux de mesma versão;
* `OpenStereo.exe` = `launcher.c` (chama `python\pythonw.exe -I -m openstereo`,
  repassando argumentos e definindo `OPENSTEREO_PLUGIN_PATH`), compilado com
  `zig cc` (`pip install ziglang`), com ícone e versão de `openstereo.rc.in`;
  `openstereo-console.bat` abre com console para ver erros.

Requisitos do build: curl, objdump, rsvg-convert, zip, python3 com Pillow e
ziglang. Não dá para rodar o resultado aqui: o teste é o usuário no Windows.

Rodar a suíte inteira antes de cada entrega; ela não pode quebrar.

## Arquitetura (detalhes em docs/ARQUITETURA.md)

* `core/` — numérico, sem Qt. Datasets imutáveis (`core/datasets.py`); dado
  bruto nunca é alterado, toda transformação gera dataset novo.
* `project.py` — modelo do projeto; camadas com dataclasses de estilo cujos
  metadados geram o painel de propriedades. **Valores padrão de parâmetros
  ficam aqui**, nunca nas funções numéricas.
* `plotting/` — renderizadores matplotlib (sem Qt); `gui/` — PySide6.
* `report.py` — relatório HTML (aba Statistics).
* **Plug-ins** (guia: `docs/PLUGINS.md`): `registry.py` (registros, sem Qt) e
  `plugin_loader.py`. O programa-base é redes, roseta, fábrica, 3D,
  estatística, falhas, paleotensão e taludes; **sismologia e paleomag são
  plug-ins** em `src/openstereo/plugins/seismology/` e `paleomag/` (ciência,
  desenho, GUI e dados de exemplo dentro de cada um); tombamento (flexural e
  direto) é o plug-in de um arquivo `plugins/toppling.py` — a análise
  cinemática do programa-base faz só deslizamento planar e em cunha. O núcleo não importa
  nada dos plug-ins nem testa `kind` deles: o que for específico entra por um
  registro. Funcionalidade nova e opcional → de preferência um plug-in.
  Plug-ins são importados como `openstereo_plugins.<nome>`; os pacotes levam a
  pasta `plugins/` para junto do executável.

## Dados de exemplo

Os do programa-base existem em dois lugares com o mesmo conteúdo:

* `sample_data/` (raiz) — usado pelos testes e copiado para o pacote Linux;
* `src/openstereo/resources/sample_data/` — vai no pacote pip.

Arquivo novo ou alterado vai para os **dois**. Extensão nova precisa ser
incluída em `[tool.setuptools.package-data]` no `pyproject.toml`.

Os de um plug-in ficam só em `src/openstereo/plugins/<nome>/sample_data/`
(registrados com `api.sample_folder`; nos testes: `SEIS_DATA`, `PMAG_DATA`
de `tests/conftest.py`, que carrega os plug-ins antes dos testes).

## Dependências

* Só numpy, matplotlib e PySide6-Essentials (nada de SciPy/GDAL; ver
  `core/distributions.py`, `core/vector_io.py`).
* As versões dos pacotes Linux e Windows ficam fixadas em `packaging/requirements-bundle.in`
  e `.txt`; mudar uma dependência no `pyproject.toml` implica conferir esses
  arquivos também.

## Plataformas

O CI (`.github/workflows/tests.yml`) roda em Linux, Windows e macOS, Python
3.10–3.13. Fora de `packaging/` (scripts de build, que rodam no Linux),
nada específico de Linux: usar `pathlib`, sem caminhos fixos nem comandos de
shell.

## Convenções científicas

* Eixos x = E, y = N, z = up; projeção no hemisfério inferior.
* Falhas: n = normal para cima (capa), s = deslizamento da capa.
  Tensão positiva.
* Paleomag: direções são vetores (I > 0 para baixo); para cima → mesma
  declinação, símbolo vazado. AMS: tensores no formato PmagPy/MagIC
  (x1 = N, x2 = E, x3 = baixo), convertidos para E, N, up.
* Bootstraps e simulações sempre com semente explícita.

## Como trabalhar

* Regras de código científico: falhar alto (sem `except` genérico nem valor
  padrão escondido), unidades e convenções explícitas, reprodutibilidade.
* Validar contra referências externas e registrar nos testes os valores de
  referência: SG2PS (paleotensão), GCMT/ISC, RFOC, FMC, PROJ (geodésia),
  PmagPy (paleomag/AMS).
* Mudanças visíveis: conferir com captura de tela offscreen antes de entregar.
* Listas de métodos na interface em ordem cronológica (paleotensão, diedros).
* Barras de ferramentas: só ícones (`gui/icons.py`: SVGs na cor do texto do
  tema; `IconToolbar.add_tool` com tooltip descritivo), em todos os painéis,
  inclusive os de plug-ins; ordem da rede em `StereonetPanel.TOOLS`.
