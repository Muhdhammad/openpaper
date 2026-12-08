OpenPaper AWS test deployment

This Compose configuration runs the OpenPaper backend on EC2 with PostgreSQL,
Redis and an external Qdrant instance. The Vite frontend deploys separately.

Hosting behavior

   EC2 runs continuously until you stop it. Login and signup do not start the
   instance, and there is no idle shutdown or automatic wake-up in this setup.
   The first backend start and first PDF processing job can download models.
   Stopping EC2 takes the backend offline; start it manually before testing.
   Its public IPv4 can change after a stop/start, so check SSH access again.

1. Launch one EC2 instance in the AWS Console

   Region: keep your selected region if the instance type is available under
   your Free account plan; otherwise use us-east-1 (N. Virginia).
   Name: openpaper-ec2
   Image: Canonical Ubuntu Server 24.04 LTS, x86_64, Free tier eligible.
   Type: m7i-flex.large (2 vCPU, 8 GiB), if offered under your Free account plan.
   Storage: 50 GiB gp3, encrypted.
   Key pair: create/download an RSA .pem key; keep it on your own computer.
   Network: default public subnet, auto-assign public IPv4 enabled.
   Security group: inbound SSH TCP 22 from My IP only.
   No inbound application/database ports are needed for the test tunnel.
   Keep outbound traffic allowed for package downloads and external APIs.

   The instance, EBS disk and public IPv4 consume credits. Check the launch
   estimate and your Billing credit balance. Eligibility and availability vary
   by account and region; do not upgrade your account plan to select a size.
   The 8 GiB starting size is an estimate, not a measured memory requirement.

2. Check out the release on EC2

   Connect to the instance using your EC2 key:

   ssh -i "$env:USERPROFILE\Downloads\YOUR_KEY.pem" ubuntu@PUBLIC_IP

   From the EC2 shell, clone the prod branch:

   git clone --branch prod https://github.com/Muhdhammad/openpaper.git ~/openpaper
   cd ~/openpaper

3. Set up the fresh EC2 host

   Run these in the EC2 SSH session:

   bash deploy/aws/install-docker.sh
   cp deploy/aws/.env.example deploy/aws/.env
   chmod 600 deploy/aws/.env
   openssl rand -hex 24
   nano deploy/aws/.env

   Set POSTGRES_PASSWORD to the generated hexadecimal password. Copy your
   existing Qdrant, Cloudflare, Gemini and optional Jina values into this file.
   Match your current embedding dimension, tokenizer and feature settings.
   Fill CLERK_ISSUER using the same Clerk instance as the frontend key.
   Set CORS_ORIGINS and CLERK_AUTHORIZED_PARTIES to your exact Vercel origin.

   Do not copy Neon DATABASE_URL or DOCKER_DATABASE_URL here. Compose generates
   the internal PostgreSQL URL consistently for all Python containers.
   The new database starts empty; no existing Neon records are copied or removed.
   If those records are needed, arrange a database transfer before using this
   database as your main workspace.

4. Build and start the backend

   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml config --quiet
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml build rag
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml up -d
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml ps -a
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml logs --tail 100 migrate rag worker dispatcher
   curl --fail http://127.0.0.1:8003/health

   Migration should exit 0; Redis/PostgreSQL should be healthy. API startup can
   take several minutes for the first sparse-model download. A healthy API does
   not prove that uploads or the Celery broker/worker work; test them below.
   If the API cannot start, inspect logs before creating the public tunnel.
   Do not run plain Compose config without --quiet: it prints credentials.

5. Start temporary public HTTPS

   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml --profile test-https up -d tunnel
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml logs --tail 100 tunnel

   Copy the https://...trycloudflare.com URL from the tunnel logs. The tunnel
   runs on EC2, so your computer can be switched off. Its URL changes when it
   restarts, and it has no production uptime guarantee. Use normal Clerk sign-in;
   do not add tunnel browser/email challenges in front of the cross-origin API.

6. Deploy the frontend on Vercel

   Use the prod branch and the frontend directory as the Vercel project root.
   Select Vite, use npm run build as the build command, and set dist as the
   output directory.
   Set VITE_CLERK_PUBLISHABLE_KEY from the same Clerk instance as CLERK_ISSUER.
   Set VITE_API_URL to the HTTPS API origin, without /api or a trailing slash.
   Keep backend credentials out of Vercel's VITE_ variables.

   Check that the Vercel origin matches the two backend origin settings.
   After changing deploy/aws/.env, recreate the Python services with:

   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml up -d

   After a tunnel URL changes, update VITE_API_URL and redeploy the frontend.
   Clerk development keys are for initial testing; configure a production
   instance with your own domain before a production launch.

7. Test and preserve data

   Sign in, upload a small PDF, wait for ready, ask a question, reload history,
   and verify a second user cannot see the first user's documents. Confirm that
   a backend restart preserves documents/history and that queued work resumes.
   Watch memory with: sudo docker stats --no-stream

   Docker named volumes store PostgreSQL, Redis, PDFs and downloaded models on
   the EC2 disk. Stopping EC2 preserves these volumes; terminating EC2 can delete
   its root disk. Never use 'down -v' unless intentionally discarding this data.
   Back up the database and PDFs off the instance before termination.

   With no active ingestion tasks, make a consistent database/PDF backup:

   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml --profile test-https stop tunnel rag worker dispatcher
   sudo docker compose --env-file deploy/aws/.env -f docker-compose.aws.yml exec -T postgres pg_dump -U openpaper -d openpaper -Fc > ~/openpaper-db.dump
   sudo docker run --rm --network none -v openpaper-aws_documents:/data:ro -v "$HOME":/backup openpaper-aws:local tar -czf /backup/openpaper-documents.tar.gz -C /data .

   Download both backups to your computer over SSH before terminating anything.
   Restart with the usual up command and then start the tunnel if testing again.
   Stopped EC2 compute is not billed, but EBS storage remains billable.

References
   AWS eligible instances: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html
   AWS credit plans: https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html
   Docker Ubuntu install: https://docs.docker.com/engine/install/ubuntu/
   Test tunnel: https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/

Updating the backend
   Pull prod on the EC2 host with git pull --ff-only and run the backend build
   and startup commands from step 4. Vercel updates the frontend separately.
