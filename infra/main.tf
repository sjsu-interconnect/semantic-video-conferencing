# TWO GPU servers for the live video call: Edge Server 1 (encoder) and Edge Server 2 (decoder),
# each on its own machine (default g5.xlarge = 1 x NVIDIA A10G), us-west-2, AWS Deep Learning AMI.
#   Client A (your laptop) --7000--> EDGE 1 --7100 (private AWS network)--> EDGE 2 --7200--> Client B (your laptop)
#   SSH, 7000 and 7200 only from your IP; 7100 only between the two edge servers.
#   A new SSH key is made here and saved in keys/edge-key.pem (never commit it).
# Start:  terraform init   then   terraform apply
# Stop:   terraform destroy      (ALWAYS - two A10G servers cost about $2 per hour together)

terraform {
  required_version = ">= 1.3"
  required_providers {
    aws   = { source = "hashicorp/aws", version = "~> 5.0" }
    tls   = { source = "hashicorp/tls", version = "~> 4.0" }
    local = { source = "hashicorp/local", version = "~> 2.4" }
  }
}

provider "aws" {
  region = var.region
}

data "aws_ami" "dlami" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["Deep Learning OSS Nvidia Driver AMI GPU PyTorch * (Ubuntu 22.04) *"]
  }
  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

# ---------------------------------------------------------------- SSH key (private key stays on your laptop)
resource "tls_private_key" "ssh" {
  algorithm = "ED25519"
}

resource "aws_key_pair" "edge" {
  key_name   = "edge-pair-key"
  public_key = tls_private_key.ssh.public_key_openssh
}

resource "local_sensitive_file" "private_key" {
  content         = tls_private_key.ssh.private_key_openssh
  filename        = "${path.module}/keys/edge-key.pem"
  file_permission = "0600"
}

# ---------------------------------------------------------------- firewall
resource "aws_security_group" "edge" {
  name        = "edge-pair-sg"
  description = "SSH/7000/7200 from my IP, 7100 between the two edge servers"

  ingress {
    description = "SSH from my IP"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["${var.my_ip}/32"]
  }
  ingress {
    description = "Client A to Edge Server 1"
    from_port   = 7000
    to_port     = 7000
    protocol    = "tcp"
    cidr_blocks = ["${var.my_ip}/32"]
  }
  ingress {
    description = "Client B to Edge Server 2"
    from_port   = 7200
    to_port     = 7200
    protocol    = "tcp"
    cidr_blocks = ["${var.my_ip}/32"]
  }
  ingress {
    description = "Edge Server 1 to Edge Server 2 (only machines in this group)"
    from_port   = 7100
    to_port     = 7100
    protocol    = "tcp"
    self        = true
  }
  egress {
    description = "all outgoing (downloads)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------------------------------------------------------------- the two GPU servers
resource "aws_instance" "edge" {
  for_each               = toset(["edge1", "edge2"])
  ami                    = data.aws_ami.dlami.id
  instance_type          = var.instance_type
  key_name               = aws_key_pair.edge.key_name
  vpc_security_group_ids = [aws_security_group.edge.id]
  user_data              = file("${path.module}/user_data.sh")

  root_block_device {
    volume_size           = var.disk_gb
    volume_type           = "gp3"
    delete_on_termination = true
  }

  lifecycle {
    ignore_changes = [ami, user_data]
  }

  tags = { Name = "edge-pair-${each.key}" }
}
