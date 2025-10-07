#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, argparse, re, soundfile as sf, librosa

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]")
def is_cjk(ch): return bool(CJK_RE.match(ch))

def parse_textgrid(path):
    tiers = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f]
    i, n = 0, len(lines)
    while i < n:
        if lines[i].startswith("item ["):
            i += 1
            name, intervals = None, []
            while i < n and not lines[i].startswith("item ["):
                ln = lines[i]
                if ln.startswith("name ="):
                    name = ln.split("=",1)[1].strip().strip('"')
                elif ln.startswith("intervals ["):
                    xmin=xmax=text=None
                    i+=1
                    while i<n and not lines[i].startswith("intervals [") and not lines[i].startswith("item ["):
                        l2=lines[i]
                        if l2.startswith("xmin ="): xmin=float(l2.split("=",1)[1].strip())
                        elif l2.startswith("xmax ="): xmax=float(l2.split("=",1)[1].strip())
                        elif l2.startswith("text ="):
                            text=l2.split("=",1)[1].strip()
                            if text.startswith('"') and text.endswith('"'): text=text[1:-1]
                        i+=1
                    if xmin is not None and xmax is not None and text is not None:
                        intervals.append((xmin,xmax,text))
                    continue
                i+=1
            if name: tiers[name]=intervals
            continue
        i+=1
    return tiers

def pick_phone_with_tone(phones, t0, t1):
    # 按与字窗重叠最大选 phone，并解析末尾 1..6
    best=None; ovbest=0.0
    for a,b,lab in phones:
        if not lab: continue
        ov=max(0.0, min(t1,b)-max(t0,a))
        if ov>ovbest: ovbest=ov; best=(a,b,lab)
    tone=None
    if best:
        m=re.search(r"([1-6])\b", best[2])
        if m: tone=int(m.group(1))
    return best, tone

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jsonl_in", type=str, required=False,
                    help="可选：含 Text/AudioPath/Tones 的 JSONL（没有 TextGrid 也能跑，走等长切窗）")
    ap.add_argument("--textgrid", type=str, required=False,
                    help="可选：TextGrid（含 words/phones），精确到字窗和调号")
    ap.add_argument("--audio", type=str, required=True, help="音频路径（与 jsonl/textgrid 对应）")
    ap.add_argument("--text", type=str, required=True, help="整句文本，用于逐字")
    ap.add_argument("--out_jsonl", type=str, required=True, help="输出训练样本 JSONL")
    ap.add_argument("--pad", type=float, default=0.02)
    ap.add_argument("--min_dur", type=float, default=0.06)
    args=ap.parse_args()

    text=args.text
    cjk=[ch for ch in text if is_cjk(ch)]
    # 1) 字窗 + tone
    segments=[]; tones=[]
    used="none"
    if args.textgrid and os.path.exists(args.textgrid):
        tiers=parse_textgrid(args.textgrid)
        words=[(a,b,t) for (a,b,t) in tiers.get("words",[]) if t and len(t)==1 and is_cjk(t)]
        phones=tiers.get("phones",[])
        used="textgrid"
        for (t0,t1,ch) in words:
            ph, tone=pick_phone_with_tone(phones, t0, t1)
            # pad/min_dur
            seg0=max(0.0, t0-args.pad); seg1=min(tiers.get("xmax",[(0,0,0)]) and 1e9, t1+args.pad)
            if seg1-seg0<args.min_dur:
                need=args.min_dur-(seg1-seg0); seg0=max(0.0, seg0-need/2); seg1+=need/2
            segments.append((seg0,seg1)); tones.append(tone)
    elif args.jsonl_in and os.path.exists(args.jsonl_in):
        # 走等长切窗 + Tones 顺序分配
        with open(args.jsonl_in,"r",encoding="utf-8") as f:
            rec=None
            for line in f:
                if not line.strip(): continue
                obj=json.loads(line)
                if obj.get("AudioPath")==args.audio or obj.get("Text")==args.text:
                    rec=obj; break
        assert rec is not None, "JSONL 中未找到匹配条目"
        tone_seq=[int(t) for t in rec.get("Tones",[]) if str(t).isdigit() and 1<=int(t)<=6]
        n=min(len(cjk), len(tone_seq))
        import soundfile as sf
        wav, sr = sf.read(args.audio, dtype="float32", always_2d=False)
        dur = len(wav)/sr
        step = dur/n if n>0 else dur
        for i in range(len(cjk)):
            if i<n:
                a=i*step; b=(i+1)*step
                segments.append((a,b)); tones.append(tone_seq[i])
            else:
                segments.append((0.0,0.0)); tones.append(None)
        used="jsonl"
    else:
        raise ValueError("需要提供 --textgrid 或 --jsonl_in 之一")

    # 2) 产出逐字训练样本（两类）
    samplerate=16000
    out=[]
    for idx, ch in enumerate(cjk):
        tone = tones[idx] if idx < len(tones) else None
        seg=segments[idx] if idx < len(segments) else (0.0,0.0)
        # 训练指令 1：闭集问答（声调是多少？）
        qa_prompt = (
            "<|audio|>\n"
            f"<|context|>字所在句子：{' '.join(cjk[max(0,idx-3):idx])}▮{' '.join(cjk[idx+1:idx+4])}<|end_of_context|>\n"
            f"<|instruction|>「{ch}」的聲調是多少？只回答“1調/2調/3調/4調/5調/6調”之一。<|end_of_instruction|>\n"
        )
        qa_answer = f"{tone}調" if tone else "6調"  # 无则给默认值，训练时可跳过
        out.append({
            "type":"qa_tone", "char":ch, "tone":tone,
            "audio": args.audio, "segment": seg,
            "prompt": qa_prompt, "answer": qa_answer
        })
        # 训练指令 2：聲調→字形（逐字纠错：只输出1个字；无法判断输出原字）
        corr_prompt = (
            "<|audio|>\n"
            f"<|context|>字所在句子：{''.join(cjk[max(0,idx-3):idx])}▮{''.join(cjk[idx+1:idx+4])}<|end_of_context|>\n"
            f"<|instruction|>你是粵語單字糾錯助手。根據音頻片段與上下文，並結合該音節聲調（{tone if tone else '未知'}調），"
            f"判斷▮位置應為哪個繁體粵語漢字。若無法判斷，請原樣輸出「{ch}」。嚴格：只輸出1個漢字。<|end_of_instruction|>\n"
        )
        out.append({
            "type":"corr_char", "char":ch, "tone":tone,
            "audio": args.audio, "segment": seg,
            "prompt": corr_prompt, "answer": ch  # 监督为原字（若你有“真字形”标签可替换）
        })

    with open(args.out_jsonl,"w",encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False)+"\n")
    print(f"[OK] 生成樣本 {len(out)} 條，來源={used} -> {args.out_jsonl}")

if __name__=="__main__":
    main()
