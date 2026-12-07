create extension if not exists vector;
create table if not exists sellers(id uuid primary key default gen_random_uuid(),name text not null,email text unique not null,password_hash text not null,created_at timestamptz not null default now());
create table if not exists stores(id uuid primary key default gen_random_uuid(),seller_id uuid not null references sellers(id) on delete cascade,name text not null,embed_key text unique not null,
 shopify_domain text,shopify_token_enc text,shopify_scopes text,shopify_connected_at timestamptz,last_sync_at timestamptz,created_at timestamptz not null default now(),unique(id,seller_id));
create index if not exists stores_seller on stores(seller_id);
create index if not exists stores_shop on stores(shopify_domain);

create table if not exists products(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,title text not null,description text not null default '',
 price numeric(12,2) not null default 0,currency text not null default 'USD',in_stock boolean not null default true,image_url text,url text,tags text not null default '',shopify_id text,views int not null default 0,
 created_at timestamptz not null default now(),updated_at timestamptz not null default now(),unique(store_id,shopify_id),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists product_chunks(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,product_id uuid not null references products(id) on delete cascade,
 idx int not null,content text not null,metadata jsonb not null default '{}',source_type text not null default 'product',embedding vector(768) not null,
 created_at timestamptz not null default now(),updated_at timestamptz not null default now(),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists policies(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,title text not null,body text not null,shopify_id text,
 created_at timestamptz not null default now(),updated_at timestamptz not null default now(),unique(store_id,shopify_id),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists policy_chunks(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,policy_id uuid not null references policies(id) on delete cascade,
 idx int not null,content text not null,metadata jsonb not null default '{}',source_type text not null default 'policy',embedding vector(768) not null,
 created_at timestamptz not null default now(),updated_at timestamptz not null default now(),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists faqs(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,question text not null,answer text not null,embedding vector(768),
 created_at timestamptz not null default now(),updated_at timestamptz not null default now(),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists orders(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,order_number text not null,customer_name text not null default '',customer_email text not null,
 items jsonb not null default '[]',total numeric(12,2) not null default 0,currency text not null default 'USD',status text not null default 'Pending' check(status in('Pending','Processing','Shipped','Delivered','Cancelled')),
 tracking_number text,expected_delivery date,is_demo boolean not null default false,shopify_id text,created_at timestamptz not null default now(),updated_at timestamptz not null default now(),
 unique(store_id,order_number),unique(store_id,shopify_id),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists chats(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,session_id text not null,
 status text not null default 'open' check(status in('open','ai_resolved','escalated','resolved')),created_at timestamptz not null default now(),updated_at timestamptz not null default now(),
 unique(store_id,session_id),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists chat_messages(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,chat_id uuid not null references chats(id) on delete cascade,
 role text not null check(role in('customer','ai','seller')),content text not null,unanswered boolean not null default false,feedback text,created_at timestamptz not null default now(),
 foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists support_tickets(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,chat_id uuid references chats(id) on delete set null,
 subject text not null,reason text not null default 'human',status text not null default 'open' check(status in('open','in_progress','resolved')),
 priority text not null default 'normal' check(priority in('urgent','normal','low')),customer_email text,created_at timestamptz not null default now(),updated_at timestamptz not null default now(),
 foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);
create table if not exists webhook_events(id uuid primary key default gen_random_uuid(),seller_id uuid not null,store_id uuid not null,delivery_id text not null,topic text not null,
 created_at timestamptz not null default now(),unique(store_id,delivery_id),foreign key(store_id,seller_id) references stores(id,seller_id) on delete cascade);

create index if not exists p_store on products(store_id,seller_id);
create index if not exists pol_store on policies(store_id,seller_id);
create index if not exists faq_store on faqs(store_id,seller_id);
create index if not exists ord_store on orders(store_id,seller_id,lower(customer_email));
create index if not exists chat_store on chats(store_id,seller_id,updated_at desc);
create index if not exists msg_chat on chat_messages(chat_id,created_at);
create index if not exists tkt_store on support_tickets(store_id,seller_id,status,priority);
create index if not exists pc_store on product_chunks(store_id,seller_id);
create index if not exists plc_store on policy_chunks(store_id,seller_id);
create index if not exists pc_vec on product_chunks using hnsw(embedding vector_cosine_ops);
create index if not exists plc_vec on policy_chunks using hnsw(embedding vector_cosine_ops);
create index if not exists faq_vec on faqs using hnsw(embedding vector_cosine_ops);
