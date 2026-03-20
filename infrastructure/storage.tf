terraform {
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.90"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "resource_group" { default = "rg-lf-databricks-poc" }
variable "location"       { default = "uksouth" }
variable "storage_name"   { default = "stlfpoc" }

resource "azurerm_resource_group" "poc" {
  name     = var.resource_group
  location = var.location
}

resource "azurerm_storage_account" "poc" {
  name                     = var.storage_name
  resource_group_name      = azurerm_resource_group.poc.name
  location                 = azurerm_resource_group.poc.location
  account_tier             = "Standard"
  account_replication_type = "LRS"
  is_hns_enabled           = true  # ADLS Gen2 hierarchical namespace
}

resource "azurerm_storage_container" "raw"         { name = "raw";         storage_account_name = azurerm_storage_account.poc.name }
resource "azurerm_storage_container" "checkpoints" { name = "checkpoints"; storage_account_name = azurerm_storage_account.poc.name }
resource "azurerm_storage_container" "delta"       { name = "delta";       storage_account_name = azurerm_storage_account.poc.name }

output "storage_account_name" { value = azurerm_storage_account.poc.name }
output "storage_primary_dfs"  { value = azurerm_storage_account.poc.primary_dfs_endpoint }
