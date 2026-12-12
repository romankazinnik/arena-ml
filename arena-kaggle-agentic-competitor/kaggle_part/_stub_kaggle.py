"""A stand-in for the kaggle command, used only by selftest_kaggle.py. It keeps what was
"submitted" in the file named by STUB_STATE and never touches the network."""
import csv
import io
import json
import os
import sys
import zipfile
from pathlib import Path

A = sys.argv[1:]
STATE = Path(os.environ["STUB_STATE"])
st = json.loads(STATE.read_text()) if STATE.exists() else {"submissions": []}
fail = os.environ.get("STUB_FAIL", "")


def opt(flag):
    return A[A.index(flag) + 1] if flag in A else None


def done(code=0):
    STATE.write_text(json.dumps(st))
    sys.exit(code)


if A == ["--version"]:
    print("Kaggle CLI 2.2.5 (stub)")
    done()
if fail == "auth":
    print("Authentication required to call the Kaggle API.", file=sys.stderr)
    done(1)
if A[:2] == ["competitions", "list"]:
    print("ref,deadline,category,reward,teamCount,userHasEntered")
    print("https://www.kaggle.com/competitions/stub-comp,2099-12-31 23:59:00,Playground,Swag,100,True")
    done()
if A[:2] == ["competitions", "download"]:
    if fail == "403":
        print("403 Client Error: Forbidden", file=sys.stderr)
        done(1)
    out = Path(opt("-p"))
    rows = 40
    with zipfile.ZipFile(out / "stub-comp.zip", "w") as z:
        z.writestr("train.csv", "id,x,target\n" + "".join(f"{i},{i % 7},{i % 2}\n" for i in range(200)))
        z.writestr("test.csv", "id,x\n" + "".join(f"{1000 + i},{i % 7}\n" for i in range(rows)))
        z.writestr("sample_submission.csv", "id,target\n" + "".join(f"{1000 + i},0.5\n" for i in range(rows)))
    done()
if A[:2] == ["config", "view"]:
    print("Configuration values from the stub\n- username: stubuser\n- path: None")
    done()
if A[:2] in (["datasets", "create"], ["datasets", "version"]):
    folder = Path(opt("-p"))
    meta = json.loads((folder / "dataset-metadata.json").read_text())
    sets = st.setdefault("datasets", {})
    if fail == "dataset":
        print("500 Server Error", file=sys.stderr)
        done(1)
    if A[1] == "create" and meta["id"] in sets:
        print(f"Dataset creation error: the slug {meta['id']} is already taken", file=sys.stderr)
        done(1)
    sets.setdefault(meta["id"], []).append({"files": sorted(p.name for p in folder.iterdir()), "args": A[2:], "title": meta["title"]})
    print("Your private Dataset is being created.")
    done()
if A[:2] == ["datasets", "status"]:
    print("pending" if fail == "dataset_pending" else "ready")
    done()
if A[:2] == ["kernels", "push"]:
    folder = Path(opt("-p"))
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    versions = st.setdefault("kernels", {}).setdefault(meta["id"], [])
    versions.append({"meta": meta, "source": (folder / meta["code_file"]).read_text()})
    print(f"Kernel version {len(versions)} successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}")
    done()
if A[:2] == ["kernels", "status"]:
    word = {"kernel_running": "RUNNING", "kernel_error": "ERROR"}.get(fail, "COMPLETE")
    print(f'{A[2]} has status "KernelWorkerStatus.{word}"')
    done()
if A[:2] == ["competitions", "submit"] and "-k" in A:
    if fail == "submit_code":
        print("403 Client Error: Forbidden for url: competitions/submissions/code", file=sys.stderr)
        done(1)
    st["submissions"].append({"file": opt("-f"), "description": opt("-m"), "kernel": opt("-k"), "version": opt("-v")})
    print("Successfully submitted")
    done()
if A[:2] == ["competitions", "submit"]:
    if fail == "submit":
        print("400 Bad Request: something is wrong", file=sys.stderr)
        done(1)
    f, m = opt("-f"), opt("-m")
    head = next(csv.reader(open(f, newline="")))
    ids = [r[0] for r in list(csv.reader(open(f, newline="")))[1:]]
    st["submissions"].append({"file": f, "description": m, "header": head, "first_ids": ids[:3], "rows": len(ids)})
    print("Successfully submitted")
    done()
if A[:2] == ["competitions", "submissions"]:
    w = io.StringIO()
    cw = csv.writer(w)
    cw.writerow(["ref", "fileName", "date", "description", "status", "publicScore", "privateScore"])
    for n, s in enumerate(st["submissions"], 1):
        pending = fail == "pending"
        cw.writerow([n, Path(s["file"]).name, "2099-01-01", s["description"],
                     "SubmissionStatus.PENDING" if pending else "SubmissionStatus.COMPLETE",
                     "" if pending else f"{0.80 + 0.01 * n:.5f}", ""])
    print(w.getvalue(), end="")
    done()
if A[:2] == ["competitions", "leaderboard"]:
    out = Path(opt("-p"))
    with zipfile.ZipFile(out / "leaderboard.zip", "w") as z:
        z.writestr("stub-comp-publicleaderboard.csv", "Rank,TeamId,TeamName,Score\n" + "".join(
            f"{i + 1},{i},team{i},{0.90 - 0.001 * i:.5f}\n" for i in range(100)))
    done()
print("stub: unknown command " + " ".join(A), file=sys.stderr)
done(2)
