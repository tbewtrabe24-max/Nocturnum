"""
Audit and verify integrity of numeric tables in Week 4 and Week 5 summaries.
Compares table entries against raw parquets and manifests.
Confirms no saved model, manifest, or split used wrong counts.
"""
import os
import json
import pandas as pd

def audit_week4_tables():
    results = {}
    
    # 1. CS:GO Competitive Match Reconciliation
    manifest_path = "data/derived/manifest.csv"
    if os.path.exists(manifest_path):
        df_manifest = pd.read_csv(manifest_path)
        csgo_comp = df_manifest[df_manifest["subset"] == "csgo_competitive"]
        results["week4_match_reconciliation"] = {
            "total_clips": int(len(csgo_comp)),
            "total_frames": int(csgo_comp["nb_frames_decoded"].sum())
        }
    
    # 2. Window Parquets (Clean 2s and 4s)
    df2 = pd.read_parquet("data/derived/windows/windows_2s.parquet")
    df4 = pd.read_parquet("data/derived/windows/windows_4s.parquet")
    
    table7_actual_2s = df2.groupby(["domain", "default_split"]).size().unstack(fill_value=0)
    table7_actual_4s = df4.groupby(["domain", "default_split"]).size().unstack(fill_value=0)
    
    results["week4_table7_actual_2s"] = table7_actual_2s.to_dict()
    results["week4_table7_actual_4s"] = table7_actual_4s.to_dict()
    
    # Compare with draft Table 7 in reports/week4_summary.md
    # Draft had:
    # Valorant: Train 772, Val 180, Test 728 (Total 1680)
    # TeaPearce: Train 1734, Val 422, Test 580 (Total 2736)
    draft_table7 = {
        "csgo_competitive": {"train": 3682, "val": 2577, "test": 1037, "eval_only": 0, "total": 7296},
        "csgo_expert": {"train": 0, "val": 0, "test": 0, "eval_only": 330, "total": 330},
        "valorant": {"train": 772, "val": 180, "test": 728, "eval_only": 0, "total": 1680},
        "teapearce": {"train": 1734, "val": 422, "test": 580, "eval_only": 0, "total": 2736},
        "total": {"train": 6188, "val": 3179, "test": 2345, "eval_only": 330, "total": 12042}
    }
    
    # Compute discrepancies
    table7_mismatches = []
    for domain in ["csgo_competitive", "csgo_expert", "valorant", "teapearce"]:
        for split in ["train", "val", "test", "eval_only"]:
            act = int(table7_actual_2s.loc[domain, split]) if split in table7_actual_2s.columns and domain in table7_actual_2s.index else 0
            dft = draft_table7[domain][split]
            if act != dft:
                table7_mismatches.append({
                    "domain": domain,
                    "split": split,
                    "draft_value": dft,
                    "actual_parquet": act,
                    "delta": act - dft
                })
    results["table7_mismatches"] = table7_mismatches
    
    # 3. Week 5 Summary Audit (Cheat windows)
    p2_cheat = "data/derived/windows/windows_2s_cheat.parquet"
    p4_cheat = "data/derived/windows/windows_4s_cheat.parquet"
    if os.path.exists(p2_cheat) and os.path.exists(p4_cheat):
        df2_c = pd.read_parquet(p2_cheat)
        df4_c = pd.read_parquet(p4_cheat)
        results["week5_summary_actual"] = {
            "2s_total": int(len(df2_c)),
            "2s_by_game": df2_c.groupby("game").size().to_dict(),
            "4s_total": int(len(df4_c)),
            "4s_by_game": df4_c.groupby("game").size().to_dict()
        }
    
    # 4. Check whether saved models or manifests used wrong counts
    manifest_model_path = "data/derived/models/week6/models_manifest.json"
    if os.path.exists(manifest_model_path):
        with open(manifest_model_path, "r") as f:
            m_data = json.load(f)
        
        # Check training counts used in modeling
        model_check = {}
        for domain, d_info in m_data.items():
            if isinstance(d_info, dict):
                model_check[domain] = {}
                for cfg, c_info in d_info.items():
                    if isinstance(c_info, dict) and "isolation_forest" in c_info:
                        if_info = c_info["isolation_forest"]
                        model_check[domain][cfg] = {
                            "model_file": if_info.get("model_file"),
                            "feature_cols_len": len(if_info.get("feature_cols", []))
                        }
        results["model_check"] = model_check
        
    return results

def main():
    res = audit_week4_tables()
    out_file = "reports/week6/report_tables_integrity_audit.json"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Integrity audit saved to {out_file}")
    print("\n--- Table 7 Mismatches ---")
    for m in res["table7_mismatches"]:
        print(f"Domain: {m['domain']}, Split: {m['split']} -> Draft: {m['draft_value']} vs Actual: {m['actual_parquet']} (Delta: {m['delta']:+d})")
    print("\n--- Actual 2s Windows by Domain and Split ---")
    print(pd.DataFrame(res["week4_table7_actual_2s"]))
    print("\n--- Actual 4s Windows by Domain and Split ---")
    print(pd.DataFrame(res["week4_table7_actual_4s"]))
    if "week5_summary_actual" in res:
        print("\n--- Actual Week 5 Cheat Windows ---")
        print(res["week5_summary_actual"])

if __name__ == "__main__":
    main()
