"""Domain-weighted sampling and scoring helpers for Practice Exam mode."""

from datetime import datetime, timezone
import random
import re
import time
import uuid

# Official exam specs anchored to vendor documentation (Microsoft Learn & Google Cloud Certification)
EXAM_SPECS: dict[str, dict] = {
    "AWS Certified Cloud Practitioner (CLF-C02)": {
        "full_questions": 65,
        "min_questions": 65,
        "max_questions": 65,
        "duration_min": 90,
        "half_questions": 33,
        "half_duration_min": 45,
        "summary": "Official CLF-C02 format: 65 multiple-choice/multiple-response questions (50 scored) · 90 min · Pass 700/1000.",
    },
    "Azure Administrator (AZ-104)": {
        "full_questions": 60,
        "min_questions": 40,
        "max_questions": 60,
        "duration_min": 120,
        "half_questions": 30,
        "half_duration_min": 60,
        "summary": "Official AZ-104 format: 40–60 questions · 100–120 min exam time (120 min with labs) · Pass 700/1000 (70%).",
    },
    "Google Cloud Associate Cloud Engineer": {
        "full_questions": 60,
        "min_questions": 50,
        "max_questions": 60,
        "duration_min": 120,
        "half_questions": 30,
        "half_duration_min": 60,
        "summary": "Official Google Cloud ACE format: 50–60 multiple-choice/select questions · 120 min (2 hours).",
    },
    "Google Cloud Professional Cloud Architect": {
        "full_questions": 60,
        "min_questions": 50,
        "max_questions": 60,
        "duration_min": 120,
        "half_questions": 30,
        "half_duration_min": 60,
        "summary": "Official Google Cloud PCA format: 50–60 multiple-choice/select questions · 120 min (2 hours).",
    },
    "Google Cloud Professional ML Engineer": {
        "full_questions": 60,
        "min_questions": 50,
        "max_questions": 60,
        "duration_min": 120,
        "half_questions": 30,
        "half_duration_min": 60,
        "summary": "Official Google Cloud PMLE format: 50–60 multiple-choice/select questions · 120 min (2 hours).",
    },
}

DEFAULT_EXAM_SPEC: dict = {
    "full_questions": 60,
    "min_questions": 50,
    "max_questions": 60,
    "duration_min": 120,
    "half_questions": 30,
    "half_duration_min": 60,
    "summary": "Standard simulation: 60 questions · 120 min (matches the 50–60 / 40–60 official exam ceiling).",
}


def recommended_exam_spec(section_names: list[str]) -> dict:
    """Return official exam question count, time limit, and reference note for `section_names`."""
    if len(section_names) == 1 and section_names[0] in EXAM_SPECS:
        return dict(EXAM_SPECS[section_names[0]])
    return dict(DEFAULT_EXAM_SPEC)


# Official exam-guide domain weights keyed by section_name -> [(tag_slug, display_label, weight), ...]
EXAM_DOMAINS: dict[str, list[tuple[str, str, float]]] = {
    "AWS Certified Cloud Practitioner (CLF-C02)": [
        ("cloud_concepts", "1. Cloud concepts", 24.0),
        ("security_and_compliance", "2. Security & compliance", 30.0),
        ("cloud_technology_and_services", "3. Cloud technology & services", 34.0),
        ("billing_pricing_and_support", "4. Billing, pricing & support", 12.0),
    ],
    "Azure Administrator (AZ-104)": [
        ("identities_and_governance", "1. Identities & governance", 22.5),
        ("implement_and_manage_storage", "2. Implement & manage storage", 17.5),
        ("deploy_and_manage_compute", "3. Deploy & manage compute", 22.5),
        ("configure_and_manage_networking", "4. Configure & manage networking", 22.5),
        ("monitor_and_maintain_resources", "5. Monitor & maintain resources", 15.0),
    ],
    "Google Cloud Associate Cloud Engineer": [
        ("setting_up_a_cloud_environment", "1. Setting up a cloud environment", 20.0),
        ("planning_and_configuring_solutions", "2. Planning & configuring solutions", 17.5),
        ("deploying_and_implementing_solutions", "3. Deploying & implementing solutions", 25.0),
        ("ensuring_successful_operation", "4. Ensuring successful operation", 20.0),
        ("configuring_access_and_security", "5. Configuring access & security", 17.5),
    ],
    "Google Cloud Professional ML Engineer": [
        ("architecting_low_code_ai_solutions", "1. Architecting low-code AI solutions", 13.0),
        ("collaborating_within_and_across_teams_to_manage_data_and_models", "2. Collaborating to manage data and models", 16.0),
        ("scaling_prototypes_into_ml_models", "3. Scaling prototypes into ML models", 21.0),
        ("serving_and_scaling_models", "4. Serving and scaling models", 20.0),
        ("automating_and_orchestrating_ml_pipelines", "5. Automating and orchestrating ML pipelines", 18.0),
        ("monitoring_ai_solutions", "6. Monitoring AI solutions", 13.0),
    ],
    "Google Cloud Professional Cloud Architect": [
        ("designing_and_planning_a_cloud_solution_architecture", "1. Designing and planning architecture", 25.0),
        ("managing_and_provisioning_a_cloud_solution_infrastructure", "2. Managing and provisioning infrastructure", 17.5),
        ("designing_for_security_and_compliance", "3. Designing for security and compliance", 17.5),
        ("analyzing_and_optimizing_technical_and_business_processes", "4. Analyzing and optimizing processes", 15.0),
        ("managing_implementation", "5. Managing implementation", 12.5),
        ("ensuring_solution_and_operations_excellence", "6. Ensuring solution & ops excellence", 12.5),
    ],
}

_DOMAIN_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "AWS Certified Cloud Practitioner (CLF-C02)": [
        ("1. Cloud concepts", re.compile(r"\b(well-architected|cloud adoption framework|\bcaf\b|economies of scale|capex|opex|agility|elasticity|stop guessing|go global|six advantages|advantages of (?:the )?(?:aws )?cloud|value proposition|cloud computing|high availability|fault toleran|decoupl|loose coupling|single point of failure|design principle|disaster recovery|pilot light|warm standby|backup and restore|multi-site|on-premises|migration strategy|7 rs|six rs|rehost|replatform|refactor|retire|retain|repurchase|relocate|migration evaluator|application discovery|iaas|paas|saas|hybrid cloud|professional services|partner network|\bapn\b|perspectives)\b", re.I)),
        ("2. Security & compliance", re.compile(r"\b(shared responsibility|\biam\b|mfa|root user|least privilege|kms|cloudhsm|encryption|shield|waf|network firewall|firewall manager|guardduty|inspector|macie|artifact|audit manager|cloudtrail|secrets manager|certificate manager|\bacm\b|cognito|security hub|detective|ddos|compliance|pci|hipaa|soc|gdpr|nacl|network acl|security group|penetration|access key|service control polic|\bscp\b|control tower|aws config|identity center|iam policy|password policy)\b", re.I)),
        ("3. Cloud technology & services", re.compile(r"\b(ec2|lambda|fargate|\beks\b|\becs\b|elastic beanstalk|lightsail|outposts|local zones|wavelength|\bs3\b|ebs|efs|glacier|fsx|snowball|snowcone|snowmobile|storage gateway|rds|aurora|dynamodb|redshift|elasticache|neptune|documentdb|vpc|route 53|cloudfront|direct connect|api gateway|transit gateway|cloudformation|cloudwatch|systems manager|step functions|sqs|sns|eventbridge|kinesis|athena|glue|emr|quicksight|sagemaker|comprehend|rekognition|polly|transcribe|translate|lex|bedrock|elb|alb|nlb|auto scaling|availability zone|edge location|aws region|workspaces|appstream|aws cli|aws sdk|management console)\b", re.I)),
        ("4. Billing, pricing & support", re.compile(r"\b(pricing calculator|cost explorer|aws budgets?|cost and usage|reserved instances?|savings plans?|spot instances?|on-demand|dedicated hosts?|consolidated billing|volume discount|free tier|support plan|basic support|developer support|business support|enterprise support|technical account manager|\btam\b|concierge|trusted advisor|\btco\b|billing|invoice|pay-as-you-go|cost allocation|cost anomaly|aws marketplace|license manager|all upfront|partial upfront|no upfront|largest discount|data transfer out)\b", re.I)),
    ],
    "Azure Administrator (AZ-104)": [
        ("1. Identities & governance", re.compile(r"\b(entra|azure ad|active directory|rbac|custom role|role assignment|azure policy|resource lock|management group|tenant|guest user|conditional access|cost management|budget|resource group)\b", re.I)),
        ("2. Implement & manage storage", re.compile(r"\b(storage account|blob|file share|azure files|azcopy|storage explorer|shared access signature|sas token|lifecycle|immutable|redundancy|lrs|grs|gzrs|zrs|access tier|cool tier|archive tier|smb)\b", re.I)),
        ("3. Deploy & manage compute", re.compile(r"\b(virtual machine|\bvm\b|\bvmss\b|scale set|availability set|availability zone|app service|container instance|aks|kubernetes|container registry|arm template|bicep|managed disk|os disk|data disk)\b", re.I)),
        ("4. Configure & manage networking", re.compile(r"\b(vnet|virtual network|subnet|nsg|network security group|asg|peering|vpn gateway|expressroute|load balancer|application gateway|azure firewall|private endpoint|service endpoint|private dns|public ip|route table|udr|bastion|traffic manager)\b", re.I)),
        ("5. Monitor & maintain resources", re.compile(r"\b(azure monitor|log analytics|action group|alert rule|metric|activity log|network watcher|diagnostics|azure backup|recovery services vault|site recovery|snapshot|restore)\b", re.I)),
    ],
    "Google Cloud Associate Cloud Engineer": [
        ("1. Setting up a cloud environment", re.compile(r"\b(project|billing|organization|folder|gcloud init|cloud shell|service account|resource hierarchy|quota|budget alert)\b", re.I)),
        ("2. Planning & configuring solutions", re.compile(r"\b(pricing calculator|machine type|custom machine|storage class|nearline|coldline|archive|standard storage|vpc|subnet|cidr|firewall rule|peering|vpn|interconnect|cloud sql|spanner|bigquery|bigtable|firestore)\b", re.I)),
        ("3. Deploying & implementing solutions", re.compile(r"\b(deploy|gcloud compute|gcloud container|gke|kubernetes|kubectl|helm|cloud run|app engine|cloud functions|compute engine|instance template|managed instance group|mig|startup script|cloud build|terraform)\b", re.I)),
        ("4. Ensuring successful operation", re.compile(r"\b(stackdriver|cloud monitoring|cloud logging|log sink|alerting|uptime check|snapshot|backup|autoscale|autoscaler|load balancer|managed disk|resize|export|audit log)\b", re.I)),
        ("5. Configuring access & security", re.compile(r"\b(iam|role|permission|principal|service account|iam policy|impersonat|kms|encryption|iap|identity-aware proxy|org policy|secret manager)\b", re.I)),
    ],
    "Google Cloud Professional Cloud Architect": [
        ("1. Designing and planning architecture", re.compile(r"\b(multi[- ]region|high availability|failover|disaster recovery|rto|rpo|spanner|bigtable|bigquery|pub/sub|dataflow|microservices|hybrid cloud|interconnect|vpc peering|shared vpc|load balanc)\b", re.I)),
        ("2. Managing and provisioning infrastructure", re.compile(r"\b(subnet|cidr|cloud dns|nat|cloud router|compute engine|gke|node pool|preemptible|spot vm|persistent disk|filestore|cloud storage|lifecycle|terraform)\b", re.I)),
        ("3. Designing for security and compliance", re.compile(r"\b(iam|kms|cmek|csek|hipaa|pci|gdpr|compliance|vpc service controls|iap|cloud armor|organization policy|audit|least privilege|beyondcorp|secret manager|binary authorization)\b", re.I)),
        ("4. Analyzing and optimizing processes", re.compile(r"\b(cost|committed use|sustained use|coldline|archive|nearline|tco|latency|throughput|budget|sla|slo|sli|migration|transfer appliance)\b", re.I)),
        ("5. Managing implementation", re.compile(r"\b(ci/cd|cloud build|canary|blue[- ]green|rolling update|cloud deploy|anthos|api gateway|apigee|cloud endpoints|gitops)\b", re.I)),
        ("6. Ensuring solution & ops excellence", re.compile(r"\b(cloud monitoring|cloud logging|trace|profiler|debugger|error reporting|prometheus|incident|ops agent|postmortem|retention)\b", re.I)),
    ],
    "Google Cloud Professional ML Engineer": [
        ("1. Architecting low-code AI solutions", re.compile(r"\b(automl|bigquery ml|bqml|vision api|natural language api|translation api|speech-to-text|document ai|recommendations ai|dialogflow|pre-trained)\b", re.I)),
        ("2. Collaborating to manage data and models", re.compile(r"\b(dataflow|dataproc|tfrecord|feature store|data validation|tfdv|preprocessing|bigquery|cloud storage|labeling|imbalanced|missing value|split)\b", re.I)),
        ("3. Scaling prototypes into ML models", re.compile(r"\b(distributed training|tpu|gpu|mirroredstrategy|multiworkermirrored|hyperparameter|vizier|custom container|pytorch|tensorflow|scikit-learn|gradient|regularization|overfitting)\b", re.I)),
        ("4. Serving and scaling models", re.compile(r"\b(endpoint|online prediction|batch prediction|serving|latency|qps|autoscaling|traffic split|canary|min_replica|explainable ai|shap|integrated gradients)\b", re.I)),
        ("5. Automating and orchestrating ML pipelines", re.compile(r"\b(pipeline|kubeflow|vertex ai pipelines|kfp|cloud composer|airflow|ci/cd|cloud build|metadata|lineage|artifact registry|schedule|trigger)\b", re.I)),
        ("6. Monitoring AI solutions", re.compile(r"\b(model monitoring|skew|drift|training-serving|feature attribution|alert|cloud monitoring|cloud logging|retrain|continuous evaluation)\b", re.I)),
    ],
}

_DOMAIN_CACHE: dict[tuple[str, str, tuple[str, ...], str], str] = {}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _classify_domain_by_content(section: str, question: dict) -> str | None:
    patterns = _DOMAIN_PATTERNS.get(section)
    if not patterns:
        return None
    answers_text = " ".join(str(a.get("text") or "") for a in (question.get("answers") or []))
    haystack = f"{question.get('prompt', '')}\n{answers_text}"
    best_label: str | None = None
    best_score = 0
    for label, pat in patterns:
        score = len(pat.findall(haystack))
        if score > best_score:
            best_score = score
            best_label = label
    return best_label if best_score > 0 else None


def question_domain_label(question: dict) -> str:
    """Return the official domain label for a question using explicit tags or scored blueprint rules."""
    section = question.get("section_name", "")
    domains = EXAM_DOMAINS.get(section)
    if not domains:
        return section or "General"

    tags = question.get("tags") or []
    cache_key = (
        str(question.get("question_id") or ""),
        section,
        tuple(str(t) for t in tags),
        str(question.get("prompt") or "")[:96],
    )
    cached = _DOMAIN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    tag_slugs = {_slug(t) for t in tags}
    resolved = None
    for slug_key, label, _ in domains:
        if slug_key in tag_slugs:
            resolved = label
            break

    if resolved is None:
        resolved = _classify_domain_by_content(section, question) or "General / Other"

    if len(_DOMAIN_CACHE) > 10000:
        _DOMAIN_CACHE.clear()
    _DOMAIN_CACHE[cache_key] = resolved
    return resolved


def _largest_remainder_allocate(buckets: list[dict], total_n: int) -> list[dict]:
    """Allocate `total_n` items across buckets proportionally to `weight` (capped by `available`)."""
    active = [b for b in buckets if b["available"] > 0]
    if not active or total_n <= 0:
        return buckets

    target_total = min(total_n, sum(b["available"] for b in active))
    weight_sum = sum(b["weight"] for b in active)
    if weight_sum <= 0:
        for b in active:
            b["weight"] = float(b["available"])
        weight_sum = sum(b["weight"] for b in active)

    shares = []
    for b in active:
        exact = target_total * b["weight"] / weight_sum
        take = min(int(exact), b["available"])
        b["target"] = take
        shares.append((exact - int(exact), b))

    remaining = target_total - sum(b["target"] for b in active)
    shares.sort(key=lambda item: item[0], reverse=True)
    while remaining > 0:
        progressed = False
        for _, b in shares:
            if remaining == 0:
                break
            if b["target"] < b["available"]:
                b["target"] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return buckets


def build_exam_plan(questions: list[dict], section_names: list[str], total_n: int) -> list[dict]:
    """Return an allocation plan showing how `total_n` questions are drawn across domains or exams."""
    pool = [q for q in questions if q.get("section_name") in set(section_names)]
    if not pool:
        return []

    target_n = min(max(1, total_n), len(pool))
    if len(section_names) == 1 and section_names[0] in EXAM_DOMAINS:
        section = section_names[0]
        domains = EXAM_DOMAINS[section]
        buckets_by_label: dict[str, list[dict]] = {label: [] for _, label, _ in domains}
        other: list[dict] = []
        for q in pool:
            lbl = question_domain_label(q)
            if lbl in buckets_by_label:
                buckets_by_label[lbl].append(q)
            else:
                other.append(q)

        tagged_count = sum(len(v) for v in buckets_by_label.values())
        if tagged_count >= min(target_n, len(domains) * 2):
            plan = [
                {"label": label, "weight": weight, "available": len(buckets_by_label[label]), "target": 0, "_pool": buckets_by_label[label]}
                for _, label, weight in domains
            ]
            _largest_remainder_allocate(plan, min(target_n, tagged_count))
            leftover = target_n - sum(row["target"] for row in plan)
            if leftover > 0 and other:
                plan.append({"label": "General / Other", "weight": 0.0, "available": len(other), "target": min(leftover, len(other)), "_pool": other})
            return [row for row in plan if row["available"] > 0]

    # Fallback: proportional/even split across selected exam sections
    by_sec: dict[str, list[dict]] = {}
    for q in pool:
        by_sec.setdefault(q["section_name"], []).append(q)
    plan = [
        {"label": sec, "weight": 1.0, "available": len(qs), "target": 0, "_pool": qs}
        for sec, qs in sorted(by_sec.items())
    ]
    return _largest_remainder_allocate(plan, target_n)


def draw_exam_questions(
    questions: list[dict],
    section_names: list[str],
    total_n: int,
    prioritize_unseen_or_wrong: bool = True,
    attempts: dict | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Sample `total_n` questions according to the exam plan and return them shuffled.

    With `prioritize_unseen_or_wrong` (the default), unanswered questions are always used first:
    each domain takes its unanswered questions, any shortfall is filled with unanswered questions
    from other domains, and previously answered questions (missed before correct) are only used
    once every unanswered question in the selected exams is already in the draw.
    """
    rng = random.Random(seed)
    plan = build_exam_plan(questions, section_names, total_n)
    attempts = attempts or {}
    target_n = sum(row["target"] for row in plan)
    picked: list[dict] = []
    seen_ids: set[str] = set()

    def take(qs: list[dict], n: int) -> int:
        count = 0
        for q in qs:
            if count >= n:
                break
            if q["question_id"] in seen_ids:
                continue
            seen_ids.add(q["question_id"])
            picked.append(q)
            count += 1
        return count

    if not prioritize_unseen_or_wrong:
        for row in plan:
            ordered = list(row["_pool"])
            rng.shuffle(ordered)
            take(ordered, row["target"])
        rng.shuffle(picked)
        return picked

    def shuffled(qs: list[dict]) -> list[dict]:
        out = list(qs)
        rng.shuffle(out)
        return out

    # 1) Unanswered questions within each domain, following the plan's weights.
    deficits: list[tuple[dict, int]] = []
    for row in plan:
        if row["target"] <= 0:
            continue
        unseen = shuffled([q for q in row["_pool"] if q["question_id"] not in attempts])
        got = take(unseen, row["target"])
        deficits.append((row, row["target"] - got))

    # 2) Fill any shortfall with unanswered questions from anywhere in the selected exams.
    remaining = target_n - len(picked)
    if remaining > 0:
        wanted = set(section_names)
        unseen_all = shuffled([
            q for q in questions
            if q.get("section_name") in wanted and q["question_id"] not in attempts
        ])
        remaining -= take(unseen_all, remaining)

    # 3) Only now fall back to answered questions: previously missed first, then correct.
    for row, deficit in deficits:
        if remaining <= 0:
            break
        if deficit <= 0:
            continue
        answered = [q for q in row["_pool"] if q["question_id"] in attempts]
        wrong = shuffled([q for q in answered if not attempts[q["question_id"]].get("correct")])
        correct = shuffled([q for q in answered if attempts[q["question_id"]].get("correct")])
        remaining -= take(wrong + correct, min(deficit, remaining))

    rng.shuffle(picked)
    return picked


def create_exam_session(
    questions: list[dict],
    section_names: list[str],
    total_n: int,
    duration_min: int,
    prioritize_unseen_or_wrong: bool = True,
    attempts: dict | None = None,
    now_ts: float | None = None,
    seed: int | None = None,
) -> dict:
    """Build a new active practice exam session dict."""
    drawn = draw_exam_questions(
        questions,
        section_names,
        total_n=total_n,
        prioritize_unseen_or_wrong=prioritize_unseen_or_wrong,
        attempts=attempts,
        seed=seed,
    )
    started = float(now_ts if now_ts is not None else time.time())
    return {
        "id": f"exam-{uuid.uuid4().hex[:10]}",
        "sections": list(section_names),
        "question_ids": [q["question_id"] for q in drawn],
        "answers": {},
        "marked": [],
        "index": 0,
        "duration_min": int(duration_min),
        "started_at": started,
        "ends_at": started + int(duration_min) * 60.0,
        "submitted_at": None,
        "auto_submitted": False,
        "result": None,
    }


def score_exam(
    exam_session: dict,
    questions_by_id: dict[str, dict],
    now_ts: float | None = None,
    auto_submitted: bool = False,
) -> tuple[dict, dict, list[tuple[dict, list[str], bool]]]:
    """Score a practice exam session and produce updated session, history entry, and attempt records."""
    at_ts = min(float(now_ts if now_ts is not None else time.time()), float(exam_session["ends_at"]))
    qids = [qid for qid in exam_session.get("question_ids", []) if qid in questions_by_id]
    user_answers = exam_session.get("answers") or {}

    correct_count = 0
    by_domain: dict[str, list[int]] = {}
    answered_records: list[tuple[dict, list[str], bool]] = []

    for qid in qids:
        q = questions_by_id[qid]
        correct_set = {a["text"] for a in q["answers"] if a["isCorrect"]}
        picked = list(user_answers.get(qid) or [])
        is_ok = bool(picked) and set(picked) == correct_set
        if is_ok:
            correct_count += 1
        dom = question_domain_label(q)
        bucket = by_domain.setdefault(dom, [0, 0])
        bucket[1] += 1
        if is_ok:
            bucket[0] += 1
        if picked:
            answered_records.append((q, picked, is_ok))

    total = len(qids)
    pct = round(correct_count * 100 / total) if total else 0
    minutes_used = max(1, round((at_ts - float(exam_session["started_at"])) / 60.0))

    result = {
        "correct": correct_count,
        "total": total,
        "pct": pct,
        "minutes_used": minutes_used,
        "by_domain": by_domain,
    }
    updated = dict(exam_session)
    updated["submitted_at"] = at_ts
    updated["auto_submitted"] = bool(auto_submitted)
    updated["result"] = result

    history_entry = {
        "id": updated["id"],
        "sections": list(updated.get("sections") or []),
        "correct": correct_count,
        "total": total,
        "pct": pct,
        "minutes_used": minutes_used,
        "auto_submitted": bool(auto_submitted),
        "by_domain": by_domain,
        "submitted_at": datetime.fromtimestamp(at_ts, tz=timezone.utc).isoformat(),
    }
    return updated, history_entry, answered_records
