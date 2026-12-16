variable "region" {
  description = "AWS region"
  type        = string
  default     = "us-west-2"
}

variable "my_ip" {
  description = "Your public IP (only this IP may connect). Find it with: curl -s https://checkip.amazonaws.com"
  type        = string
}

variable "instance_type" {
  description = "GPU server type for BOTH edge servers (g5.xlarge = 1 x NVIDIA A10G, g4dn.xlarge = 1 x T4)"
  type        = string
  default     = "g5.xlarge"
}

variable "disk_gb" {
  description = "Disk size in GB per server (AMI + models)"
  type        = number
  default     = 120
}
