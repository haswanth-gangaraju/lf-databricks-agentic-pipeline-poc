terraform {
  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.40"
    }
  }
}

provider "databricks" {
  host  = var.databricks_host
  token = var.databricks_token
}

variable "databricks_host"  { type = string }
variable "databricks_token" { type = string }
variable "node_type_id"     { default = "Standard_DS3_v2" }

# Job cluster — auto-terminates after pipeline run
resource "databricks_cluster" "pipeline_cluster" {
  cluster_name            = "lf-agentic-pipeline-cluster"
  spark_version           = "14.3.x-scala2.12"
  node_type_id            = var.node_type_id
  autotermination_minutes = 20

  spark_conf = {
    "spark.databricks.delta.preview.enabled" = "true"
    "spark.sql.extensions"                   = "io.delta.sql.DeltaSparkSessionExtension"
    "spark.sql.catalog.spark_catalog"        = "org.apache.spark.sql.delta.catalog.DeltaCatalog"
  }

  library {
    pypi { package = "langchain>=0.2.0" }
  }
  library {
    pypi { package = "langchain-openai>=0.1.0" }
  }

  autoscale {
    min_workers = 1
    max_workers = 4
  }
}

output "cluster_id" {
  value = databricks_cluster.pipeline_cluster.id
}
