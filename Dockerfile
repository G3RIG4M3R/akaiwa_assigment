# Evaluation image: exactly what runs on tournament day.
# Participants validate against this so "works locally" means "works on tournament day".
#
#   docker build -t akaiwa-eval .
#   docker run --rm --network none -m 2g --cpus 2 -v "$PWD/teamname.zip:/sub.zip:ro" \
#       akaiwa-eval validate /sub.zip
#
# Tournament day (note: the memory/CPU caps bound the whole container -
# runner plus both bots - not each bot individually):
#   docker run --rm --network none -m 4g --cpus 4 \
#       -v "$PWD/submissions:/subs:ro" \
#       -v "$PWD/tournament:/out" akaiwa-eval bracket /subs -o /out
# Submissions can be mounted read-only: zips are extracted into /out/kits.

FROM python:3.12-slim

WORKDIR /akaiwa
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e . \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

ENTRYPOINT ["akaiwa"]
CMD ["--help"]
