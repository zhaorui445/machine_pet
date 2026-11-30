"""Acquire a pinned Apache DolphinScheduler Chinese documentation validation pilot."""
from collections import Counter
from datetime import datetime, timezone
import json, re, sqlite3, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_dubbo_docs_validation import sha, digest, save, clean_blocks, quality_reason as base_quality_reason

REPO="apache/dolphinscheduler"; COMMIT="76ee050801fc726f0a69615666481a9eed2ea46a"; LICENSE="Apache-2.0"; LICENSE_URL="https://www.apache.org/licenses/LICENSE-2.0"; ATTRIBUTION="Apache DolphinScheduler project and documentation contributors"; BATCH="dolphinscheduler-docs-validation-r1"
FILES=[
    "docs/docs/zh/about/introduction.md",
    "docs/docs/zh/architecture/design.md",
    "docs/docs/zh/guide/start/quick-start.md",
]; MAX_ROWS=9

def fetch(url):
    last_error = None
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"PetLMResearch/1.0 (pinned DolphinScheduler Chinese docs screening)"}),timeout=60) as r:
                data=r.read(); rec={"url":url,"final_url":r.geturl(),"http_status":r.status,"retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"bytes":len(data),"sha256":sha(data),"attempt":attempt+1}
            break
        except Exception as error:
            last_error = error
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if rec["http_status"]!=200: raise ValueError(f"Unexpected HTTP status: {url}")
    return data,rec

def title_of(md):
    m=re.match(r"\A---\s*\n(.*?)\n---\s*\n",md,flags=re.S); t=re.search(r"(?m)^title:\s*[\"']?(.*?)[\"']?\s*$",m.group(1)) if m else None; return t.group(1).strip() if t else None

def qreason(text):
    if re.match(r"^(?:上面|下面|上述|这种|此前|前面|如下|如上)",text): return "context_dependent"
    if re.search(r"\bTODO\b|\bFIXME\b|此处省略|见下图|如下图",text): return "incomplete_or_placeholder"
    r=base_quality_reason(text)
    if r: return r
    if len(re.findall(r"[\u3400-\u9fff]",compact(text)))/max(1,len(compact(text)))<.68: return "low_chinese_ratio"
    if re.search(r"(?:的的|了了|。。|，，|,,|关系数据数据库|他们的数据)",text): return "obvious_wording_defect"

def main():
    project,ledger=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(); cycle=ledger/"data/petlm/experiments/foundation-chinese-quality-cycle-r1"; out=cycle/BATCH
    if (out/"manifest.json").exists(): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    part={"kind":"apache_dolphinscheduler_chinese_docs_validation_partition_r1","status":"validation_role_fixed_before_text_download","recorded_at_utc":datetime.now(timezone.utc).isoformat(),"training_sources":[],"validation_sources":[REPO],"test_sources":[],"source_group_rule":"This pinned Apache DolphinScheduler Chinese documentation source group is validation-only and cannot be used for training.","source":{"repo":REPO,"commit":COMMIT,"role":"validation_only","license":LICENSE,"license_url":LICENSE_URL,"attribution":ATTRIBUTION,"files":FILES,"content_scope":"Original Chinese documentation prose only; code, examples, links, images, and third-party material excluded."},"training_started":False}
    pp=out/"source-partition-r1.json"; save(pp,part); sel={"kind":"fixed_apache_dolphinscheduler_chinese_validation_selection_r1","fixed_at_utc":datetime.now(timezone.utc).isoformat(),"source_partition_sha256":digest(pp),"documents":[{"repo":REPO,"commit":COMMIT,"path":p,"role":"validation_only","source_group":REPO,"license":LICENSE} for p in FILES]}; sp=out/"source-selection-r1.json"; save(sp,sel)
    baseurl=f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"; ev=out/"license-evidence"; ev.mkdir(exist_ok=True); evid={}
    atom,rec=fetch("https://github.com/apache/dolphinscheduler/commits/dev.atom"); (ev/"revision.atom").write_bytes(atom); save(ev/"revision.atom.receipt.json",rec); evid["revision.atom"]=rec
    for n,p in (("repository-license.txt","LICENSE"),("repository-readme.md","README.md"),("chinese-readme.md","README_zh_CN.md")):
        data,rec=fetch(f"{baseurl}/{p}"); dest=ev/n; dest.write_bytes(data); save(dest.with_suffix(dest.suffix+".receipt.json"),rec); evid[n]=rec
    lic=(ev/"repository-license.txt").read_text(encoding="utf-8-sig"); readme=(ev/"repository-readme.md").read_text(encoding="utf-8-sig"); zh=(ev/"chinese-readme.md").read_text(encoding="utf-8-sig")
    if "Apache License" not in lic or "Version 2.0" not in lic or "DolphinScheduler" not in readme or "中文版" not in readme or "DolphinScheduler" not in zh: raise ValueError("License or official Chinese scope could not be verified")
    save(out/"license-evidence-manifest-r1.json",{"kind":"apache_dolphinscheduler_chinese_docs_license_evidence_r1","status":"repository_apache_2_license_and_official_chinese_docs_scope_verified","interpretation":"Pinned root LICENSE is Apache-2.0; README and README_zh_CN identify the official DolphinScheduler project and Chinese documentation. Selected docs/docs/zh files are validation-only; exclude code, assets and third-party content.","partition_sha256":digest(pp),"selection_sha256":digest(sp),"files":evid,"bodies_downloaded_before_partition":False})
    docs=[]; raw=out/"raw"
    for p in FILES:
        data,rec=fetch(f"{baseurl}/{p}"); rp=raw/p; rp.parent.mkdir(parents=True,exist_ok=True); rp.write_bytes(data); save(rp.with_suffix(rp.suffix+".receipt.json"),rec); body=data.decode("utf-8-sig"); docs.append({"repo":REPO,"commit":COMMIT,"path":p,"role":"validation_only","source_group":REPO,"license":LICENSE,"title":title_of(body) or p.rsplit("/",1)[-1],"attribution":ATTRIBUTION,"origin":f"https://github.com/{REPO}/blob/{COMMIT}/{p}","history_url":f"https://github.com/{REPO}/commits/{COMMIT}/{p}","raw_path":str(rp.relative_to(out)),"raw_sha256":rec["sha256"],"bytes":len(data)})
    base=project/"data/petlm/prepared-chinese-v26r1-strict"; tok=project/"data/petlm/tokens-chinese-v26r1-strict-24k"; pm=json.loads((base/"clean-index.meta.json").read_text(encoding="utf-8")); tm=json.loads((tok/"manifest.json").read_text(encoding="utf-8"));
    if checksum(base/"manifest.json")!=pm["snapshot_manifest_sha256"] or checksum(base/"clean-index.sqlite")!=pm["index_sha256"] or checksum(tok/"tokenizer.model")!=tm["tokenizer_sha256"]: raise ValueError("Parent/index/tokenizer integrity failed")
    tokenizer=spm.SentencePieceProcessor(model_proto=(tok/"tokenizer.model").read_bytes()); history_files=[p for p in cycle.rglob("review.json") if p!=out/"review.json"]; historical=set(); hrows=0
    for p in history_files:
        try: prior=json.loads(p.read_text(encoding="utf-8"))
        except Exception: continue
        if "pending" in prior.get("status",""): continue
        for old in prior.get("rows",[]):
            if old.get("human_decision") in ("pass","fail","reject") and old.get("text"): historical.update(fingerprints(old["text"])); hrows+=1
    db=sqlite3.connect((base/"clean-index.sqlite").resolve().as_uri()+"?mode=ro",uri=True); cand=[]; rej=Counter()
    try:
        for d in docs:
            for idx,b in enumerate(clean_blocks((out/d["raw_path"]).read_text(encoding="utf-8-sig"))):
                if not b.strip(): continue
                text=normalize(re.sub(r"\s+"," ",b.strip())); reason=qreason(text)
                if reason: rej[f"{reason}/{d['path']}"]+=1; continue
                full,prefix=canonical_hashes(text)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1",(full,prefix)).fetchone(): rej[f"parent_full_prefix/{d['path']}"]+=1; continue
                if fingerprints(text)&historical: rej[f"historical_review_fingerprint/{d['path']}"]+=1; continue
                enc=tokenizer.encode(text)
                if tokenizer.unk_id() in enc or compact(tokenizer.decode(enc))!=compact(text): rej[f"tokenizer_roundtrip/{d['path']}"]+=1; continue
                cand.append({"id":full,"source":REPO,"source_group":REPO,"text":text,"split":"validation","split_group":REPO+":"+d["path"],"source_path":d["path"],"title":d["title"],"origin":d["origin"],"history_url":d["history_url"],"attribution":ATTRIBUTION,"license":LICENSE,"license_url":LICENSE_URL,"commit":COMMIT,"raw_sha256":d["raw_sha256"],"block_index":idx,"tokens_with_eos":len(enc)+1,"human_review_status":"pending","human_decision":None,"reviewer":None,"training_eligible":False})
    finally: db.close()
    grouped={}; seen=set(); rej2=Counter()
    for row in cand:
        f=fingerprints(row["text"])
        if f&seen: rej2["candidate_fingerprint_duplicate"]+=1; continue
        seen.update(f); grouped.setdefault(row["source_path"],[]).append(row)
    rej.update(rej2); rows=[]
    while len(rows)<MAX_ROWS and any(grouped.values()):
        for p in FILES:
            if grouped.get(p) and len(rows)<MAX_ROWS: rows.append(grouped[p].pop(0))
    save(out/"review.json",{"status":"pending_human_review","scope":"Only displayed sample rows are reviewable; unsampled candidates are not admitted.","source_roles_fixed_before_sampling":True,"parent_full_prefix_check":"completed","historical_review_fingerprint_check":"completed","historical_review_files_checked":len(history_files),"historical_review_rows_checked":hrows,"rows":rows})
    lines=["# Apache DolphinScheduler 中文文档独立验证候选审核批次 r1","","用途仅限独立验证，不进入训练。固定 Apache DolphinScheduler 官方中文文档提交；根目录 LICENSE 为 Apache-2.0，README 明确中文版文档。只保留连续中文说明正文，排除代码、示例、链接、图片和第三方材料。",f"已对父模型全文/前缀索引和 {hrows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。",""]
    for i,row in enumerate(rows,1): lines += [f"## DS-ZH-R1-{i:03d} · 独立验证",f"文件：{row['source_path']}",f"标题：{row['title']}",f"来源：{row['origin']}",f"作者历史：{row['history_url']}",f"署名：{ATTRIBUTION}",f"许可：Apache-2.0 · {LICENSE_URL}","",row["text"],"","人工结论：待审核","审核人：","理由：",""]
    (out/"review.md").write_text("\n".join(lines),encoding="utf-8"); tokens=sum(r["tokens_with_eos"] for r in rows); audit={"status":"complete_no_matches" if not any("parent_full_prefix" in k or "historical_review_fingerprint" in k for k in rej) else "completed_with_rejections","historical_review_files_checked":len(history_files),"historical_review_rows_checked":hrows,"candidate_rows_after_parent_and_history_dedup":len(cand),"candidate_parent_overlap_rows_rejected":sum(v for k,v in rej.items() if "parent_full_prefix" in k),"candidate_history_overlap_rows_rejected":sum(v for k,v in rej.items() if "historical_review_fingerprint" in k)}; save(out/"history-dedup-audit.json",audit)
    manifest={"kind":"apache_dolphinscheduler_chinese_docs_independent_validation_pilot_r1","status":"pending_human_review","source_partition_sha256":digest(pp),"source_selection_sha256":digest(sp),"license_evidence_sha256":checksum(out/"license-evidence-manifest-r1.json"),"parent_manifest_sha256":checksum(base/"manifest.json"),"tokenizer_sha256":tm["tokenizer_sha256"],"source":{"repo":REPO,"commit":COMMIT,"role":"validation_only","license":LICENSE},"documents":docs,"review_rows":len(rows),"candidate_validation_tokens_with_eos":tokens,"history_dedup_audit":audit,"rejected":dict(rej),"human_review_completed":False,"candidate_pool_admitted":False,"training_ready":False,"training_started":False,"sft_allowed":False,"limitations":["Technical documentation is not natural daily dialogue.","Candidate rows are not approved until individually reviewed.","The sample is not a frozen blind benchmark."]}; save(out/"manifest.json",manifest)
    rel=f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"; rp=cycle/"corpus-readiness-r1.json"; ready=json.loads(rp.read_text(encoding="utf-8")); ready.setdefault("pending_candidate_pilots",{})[BATCH]={"path":f"{rel}/manifest.json","review_path":f"{rel}/review.md","source":REPO,"role":"validation_only","rows":len(rows),"candidate_validation_tokens":tokens,"license":LICENSE,"status":"pending_human_review","approved_tokens":0,"training_started":False}; ready["updated_date"]=datetime.now(timezone.utc).date().isoformat(); ready["training_ready"]=False; save(rp,ready)
    cp=cycle/"cycle-status-r1.json"; status=json.loads(cp.read_text(encoding="utf-8")); status.update(status="validation_candidate_pending_review_corpus_not_ready",foundation_training_allowed=False,sft_allowed=False); status.setdefault("candidate_pilots",{})[BATCH]={"path":f"{rel}/manifest.json","review_path":f"{rel}/review.md","status":"pending_human_review","training_source_groups":[],"independent_validation_source_groups":[REPO],"reviewed_rows":0,"candidate_validation_rows":len(rows),"candidate_validation_tokens":tokens,"approved_train_rows":0,"approved_train_tokens":0,"approved_validation_rows":0,"approved_validation_tokens":0,"candidate_pool_admitted":False,"training_ready":False,"training_started":False}; status.setdefault("artifacts",{})[BATCH]={"path":f"{rel}/manifest.json","sha256":checksum(out/"manifest.json")}; status["artifacts"]["corpus_readiness_audit"]["sha256"]=checksum(rp); status["next_action"]=f"Review the {len(rows)} displayed Apache DolphinScheduler Chinese validation candidates in {rel}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."; save(cp,status)
    print(json.dumps({"status":"pending_human_review","review_path":str(out/"review.md"),"review_rows":len(rows),"candidate_validation_tokens_with_eos":tokens,"history_dedup_audit":audit,"rejected":dict(rej),"approved_tokens_added":0,"training_started":False},ensure_ascii=False))

if __name__=="__main__": main()
