import json


def record(output, log, row):
    line = json.dumps({"version": 1, **row}, allow_nan=False)
    output.write((line + "\n").encode())
    if row["phase"] == "evaluation":
        print(line, flush=True)
        print(line, file=log, flush=True)


def record_evaluations(run, checkpoint, rows):
    with (run / "evaluations.jsonl").open("a") as output:
        for row in rows:
            line = json.dumps(dict(version=1, checkpoint=str(checkpoint), **row))
            print(line)
            print(line, file=output)
