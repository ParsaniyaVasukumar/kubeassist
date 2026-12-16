"""Appends 31 harder questions (paraphrased, numeric, multi-doc, YAML, near-domain unanswerable).
Safe to run twice: questions that already exist are skipped.

  python evals/add_round2.py
  python -m evals.validate_set
"""
import json
from pathlib import Path

C = "concepts/"
T = "tasks/"
NEW = [
    # ---- paraphrased / vague wording ----
    ("lookup", "My pod keeps crashing and restarting. How do I find out why?",
     "Use kubectl describe pod to see events and the last exit state, and kubectl logs (with --previous) to read the crashed container's logs.",
     [T + "debug/debug-application/debug-pods.md", T + "debug/debug-application/determine-reason-pod-failure.md",
      T + "debug/debug-application/debug-running-pod.md"]),
    ("lookup", "How can I keep new Pods from being placed on one specific node?",
     "Taint the node (for example with the NoSchedule effect); taints repel Pods that do not have a matching toleration.",
     [C + "scheduling-eviction/taint-and-toleration.md"]),
    ("lookup", "How do I run a task that should run once until it finishes successfully?",
     "Use a Job, which runs Pods until a specified number of them terminate successfully.",
     [C + "workloads/controllers/job.md"]),
    ("lookup", "How can I make my app container wait until a dependency is ready before it starts?",
     "Use init containers, which can block or delay app container startup until preconditions are met.",
     [C + "workloads/pods/init-containers.md"]),
    ("lookup", "How do I roll out a new version of my app without downtime?",
     "Update the Deployment's Pod template; the default RollingUpdate strategy gradually replaces old Pods with new ones while keeping capacity available.",
     [C + "workloads/controllers/deployment.md", T + "run-application/update-deployment-rolling.md"]),
    ("lookup", "How do I make sure one copy of a Pod runs on every node?",
     "Use a DaemonSet.",
     [C + "workloads/controllers/daemonset.md"]),
    ("lookup", "How can I route web traffic to different Services based on hostname and URL path?",
     "Use an Ingress (with an Ingress controller) that defines host and path rules; the Gateway API is the newer alternative.",
     [C + "services-networking/ingress.md", C + "services-networking/gateway.md"]),
    ("lookup", "What is the difference between resource requests and limits?",
     "Requests are what the scheduler uses to place a Pod and what is reserved for it; limits are the maximum a container may use, enforced by CPU throttling or memory OOM kills.",
     [C + "configuration/manage-resources-containers.md"]),
    # ---- specific numbers / field names ----
    ("lookup", "What is the default termination grace period for a Pod?",
     "30 seconds.",
     [C + "workloads/pods/pod-termination.md", C + "workloads/pods/pod-lifecycle.md"]),
    ("lookup", "What is the default value of periodSeconds for a probe?",
     "10 seconds.",
     [C + "workloads/pods/probes.md"]),
    ("lookup", "What is the default value of revisionHistoryLimit in a Deployment?",
     "10.",
     [C + "workloads/controllers/deployment.md"]),
    ("lookup", "What is the default progressDeadlineSeconds of a Deployment?",
     "600 seconds.",
     [C + "workloads/controllers/deployment.md"]),
    ("lookup", "How many successful and failed finished Jobs does a CronJob keep by default?",
     "3 successful Jobs and 1 failed Job (successfulJobsHistoryLimit 3, failedJobsHistoryLimit 1).",
     [C + "workloads/controllers/cron-jobs.md"]),
    ("lookup", "What imagePullPolicy is set automatically when the image tag is :latest?",
     "Always.",
     [C + "containers/images.md"]),
    ("lookup", "What is the recommended maximum number of Pods per node?",
     "No more than 110 Pods per node.",
     ["setup/best-practices/cluster-large.md"]),
    # ---- multi-doc ----
    ("multi_doc", "How do liveness and readiness probes differ, and what happens to traffic when a readiness probe fails?",
     "A failing liveness probe makes the kubelet restart the container; a failing readiness probe marks the Pod not ready so it stops receiving Service traffic.",
     [C + "workloads/pods/probes.md", T + "configure-pod-container/configure-liveness-readiness-startup-probes.md",
      C + "workloads/pods/pod-lifecycle.md"]),
    ("multi_doc", "How do Ingress and a LoadBalancer Service differ for exposing an application?",
     "A LoadBalancer Service exposes a Service through an external (cloud) load balancer; an Ingress adds HTTP(S) routing rules (hosts, paths) handled by an Ingress controller.",
     [C + "services-networking/ingress.md", C + "services-networking/service.md"]),
    ("multi_doc", "How does a StatefulSet get persistent storage for each Pod, and how are the volumes provisioned?",
     "volumeClaimTemplates create a PersistentVolumeClaim per Pod; the PVs are provisioned statically or dynamically through a StorageClass.",
     [C + "workloads/controllers/statefulset.md", C + "storage/persistent-volumes.md", C + "storage/storage-classes.md"]),
    ("multi_doc", "How do ServiceAccounts and RBAC work together to let a Pod call the Kubernetes API?",
     "The Pod runs as a ServiceAccount; a Role or ClusterRole defines permissions and a RoleBinding or ClusterRoleBinding grants them to that ServiceAccount.",
     [T + "configure-pod-container/configure-service-account.md", "reference/access-authn-authz/rbac.md"]),
    ("multi_doc", "How do taints and nodeSelector differ in controlling where Pods run?",
     "nodeSelector attracts a Pod to nodes with matching labels; taints repel Pods from a node unless they have a matching toleration.",
     [C + "scheduling-eviction/taint-and-toleration.md", C + "scheduling-eviction/assign-pod-node.md"]),
    ("multi_doc", "What happens to Pods when I drain a node, and how can I keep my application available meanwhile?",
     "Draining evicts the Pods from the node; a PodDisruptionBudget limits how many Pods of an application can be unavailable during voluntary disruptions like this.",
     [T + "administer-cluster/safely-drain-node.md", C + "workloads/pods/disruptions.md", T + "run-application/configure-pdb.md"]),
    ("multi_doc", "What must be in place for the HorizontalPodAutoscaler to scale on CPU utilization?",
     "Containers must define CPU resource requests, and a metrics source such as Metrics Server must be running.",
     [C + "workloads/autoscaling/horizontal-pod-autoscale.md", C + "configuration/manage-resources-containers.md"]),
    # ---- yaml ----
    ("yaml", "Show a Deployment manifest with 3 replicas of nginx:1.14.2.",
     "A Deployment (apps/v1) with replicas: 3, a selector matching the Pod labels (app: nginx), and a container using image nginx:1.14.2 on port 80.",
     [C + "workloads/controllers/deployment.md"]),
    ("yaml", "Write a Job manifest that computes pi to 2000 places using perl.",
     "A Job whose Pod template runs the perl image with command perl -Mbignum=bpi -wle 'print bpi(2000)', with restartPolicy Never.",
     [C + "workloads/controllers/job.md"]),
    ("yaml", "Show a RoleBinding that gives the user jane read access to Pods in the default namespace.",
     "A RoleBinding in namespace default with subjects kind User name jane and roleRef to the Role pod-reader.",
     ["reference/access-authn-authz/rbac.md"]),
    ("yaml", "Show a Pod that sets an environment variable from a key in a ConfigMap.",
     "A container env entry using valueFrom.configMapKeyRef with the ConfigMap name and key.",
     [T + "configure-pod-container/configure-pod-configmap.md", C + "configuration/configmap.md"]),
    # ---- near-domain unanswerable ----
    ("unanswerable", "How do I set up ArgoCD for GitOps on my cluster?", "I don't know based on the documentation.", []),
    ("unanswerable", "How do I back up my persistent volumes to S3 with Velero?", "I don't know based on the documentation.", []),
    ("unanswerable", "How do I install a Helm chart with custom values?", "I don't know based on the documentation.", []),
    ("unanswerable", "What is the default etcd storage quota in a managed GKE cluster?", "I don't know based on the documentation.", []),
    ("unanswerable", "Which CNI plugin has the best network performance in benchmarks?", "I don't know based on the documentation.", []),
]

p = Path(__file__).parent / "eval_set.json"
items = json.loads(p.read_text(encoding="utf-8"))
existing = {i["question"] for i in items}
next_id = max(int(i["id"][1:]) for i in items) + 1
added = 0
for t, q, a, s in NEW:
    if q in existing:
        continue
    items.append({"id": f"q{next_id:03d}", "type": t, "question": q, "reference_answer": a, "expected_sources": s})
    next_id += 1
    added += 1
p.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Added {added} questions. Total now: {len(items)}")
