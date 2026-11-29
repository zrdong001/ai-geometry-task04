"""Audit the sealed comparison, independent execution path and offline browser UI."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from playwright.sync_api import expect, sync_playwright


ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"策略实验"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_without_key(score):
    """Run from a clean folder with only inference inputs and code; no scoring fixtures."""
    with tempfile.TemporaryDirectory() as directory:
        common=Path(directory)
        lab=common/"study"
        lab.mkdir()
        for name in ("check_layout.py","model_io.py","box_mesh.py"):
            shutil.copy2(ROOT/name,common/name)
        for name in ("plan_engine.py","run_plan.py","cases.json","ai_plan.json"):
            shutil.copy2(STUDY/name,lab/name)
        cmd=[sys.executable,"-X","utf8","run_plan.py","cases.json","ai_plan.json","--output","audit.json"]
        subprocess.run(cmd,cwd=lab,check=True,capture_output=True)
        reports={c["id"]:c["audit"] for c in read(lab/"audit.json")["cases"]}
        assert all(reports[c["id"]]==c["runs"]["ai"] for c in score["cases"])
        # A stale plan must not silently drive a different scene packet.
        with (lab/"cases.json").open("ab") as altered:
            altered.write(b" ")
        stale=subprocess.run(cmd,cwd=lab,capture_output=True)
        assert stale.returncode!=0


def main():
    score=read(STUDY/"scorecard.json")
    seal=read(STUDY/"ai_seal.json")
    for key,name in (("inputSha256","cases.json"),("truthSha256","truth.json"),
                     ("protocolSha256","protocol.json"),("planSha256","ai_plan.json")):
        assert sha256((STUDY/name).read_bytes()).hexdigest()==seal[key]==score[key]
    test_without_key(score)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge")
        try:
            page=browser.new_page(viewport={"width":1280,"height":800})
            errors=[];external=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("http:","https:")) else None)
            page.context.set_offline(True)
            page.goto((ROOT.parent/"家具摆放检查.html").as_uri()+"#experiment/S12")
            q=page.locator
            expect(q("#exp-case")).to_have_value("S12")
            for case in score["cases"]:
                q("#exp-case").select_option(case["id"])
                expect(q("#exp-plan")).not_to_be_visible()
                expect(q("#exp-reveal")).to_be_disabled()
                q("#exp-ai").click()
                expect(q("#exp-plan-reason")).to_have_text(case["runs"]["ai"]["reason"])
                expect(q("#exp-comparison")).not_to_be_visible()
                q("#exp-reveal").click()
                expect(q("#exp-comparison")).to_contain_text(case["truth"]["overall"])
                if case["id"]=="S12":
                    for v in ("0.760","2.512"):
                        expect(q("#exp-result-table")).to_contain_text(v)
                    expect(q("#exp-case-sensitivity")).to_contain_text("5 mm")
                q("#exp-score-tab").click()
                expect(q("#exp-score-table")).to_contain_text("48 / 48")
                expect(q("#exp-semantic-control")).to_contain_text("11/12")
            page.set_viewport_size({"width":340,"height":700})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            q("#formal-tab").click()
            q("#check-door").click()
            expect(q("#evidence-value")).to_contain_text("0.470")
            q("#show-ai").click()
            expect(q("#real-glb-clearance")).to_contain_text("0.470")
            expect(q("#real-glb-plan")).to_contain_text("P005")
            assert not errors and not external,(errors,external)
        finally:
            browser.close()
    print("PASS: frozen inputs and answers, 12 audits without truth, stale packet rejection and offline UI")


if __name__=="__main__":
    main()
